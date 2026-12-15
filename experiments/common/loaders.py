"""
Shared data, split-manifest, and model loaders for NetMAHIB experiments.
Reads read-only sources from config.yaml; writes split_manifest.csv to cached_predictions/.
"""

from __future__ import annotations
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import yaml

COMMON_DIR = Path(__file__).resolve().parent
CONFIG_PATH = COMMON_DIR / "config.yaml"


def load_config() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def import_twin_constants(cfg: dict):
    server_dir = str(Path(cfg["paths"]["repo_root"]) / "server")
    if server_dir not in sys.path:
        sys.path.insert(0, server_dir)
    from ml.twin.constants import FEATURE_TIERS, FORBIDDEN_FEATURES, DX_MAP, SPLIT_SEED
    return FEATURE_TIERS, FORBIDDEN_FEATURES, DX_MAP, SPLIT_SEED


def assert_zero_forbidden(feature_list: List[str], forbidden: List[str], context: str = "") -> None:
    stripped = [f.replace("feat_", "") for f in feature_list]
    bad = [f for f in stripped if f in forbidden]
    assert len(bad) == 0, f"LEAKAGE DETECTED ({context}): forbidden features present: {bad}"


def load_and_verify_splits(cfg: dict) -> Tuple[Dict[str, Set[str]], str]:
    splits_path = Path(cfg["paths"]["splits_json"])
    with open(splits_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    splits = {
        "train": set(raw["train"]),
        "val": set(raw["val"]),
        "test": set(raw["test"]),
    }
    assert len(splits["train"] & splits["val"]) == 0, "LEAKAGE: train/val subject overlap!"
    assert len(splits["train"] & splits["test"]) == 0, "LEAKAGE: train/test subject overlap!"
    assert len(splits["val"] & splits["test"]) == 0, "LEAKAGE: val/test subject overlap!"
    return splits, sha256_file(splits_path)


def build_and_save_split_manifest(df_all: pd.DataFrame, splits: Dict[str, Set[str]], out_csv: Path) -> str:
    """
    Build experiments/cached_predictions/split_manifest.csv containing one row per subject
    with partition, baseline_diagnosis, ever_converted, raw_visits, time_axis_visits.
    """
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    sid_to_part = {}
    for part, sids in splits.items():
        for sid in sids:
            sid_to_part[sid] = part

    records = []
    for sid, grp in df_all.groupby("subject_id"):
        grp_t = grp[(grp["exclude_time_axis"] == 0) & grp["DIAGNOSIS"].notna()].sort_values("visit_month")
        bl_dx = int(grp_t.iloc[0]["DIAGNOSIS"]) if len(grp_t) > 0 else np.nan
        dxs = grp_t["DIAGNOSIS"].dropna().astype(int).values
        ever_conv = int((len(dxs) > 0) and (dxs[0] < 3) and (3 in dxs[1:]))
        records.append({
            "subject_id": sid,
            "partition": sid_to_part.get(sid, "UNASSIGNED"),
            "baseline_diagnosis": bl_dx,
            "ever_converted": ever_conv,
            "raw_visits": int(len(grp)),
            "time_axis_visits": int(len(grp_t)),
        })

    manifest_df = pd.DataFrame(records).sort_values(["partition", "subject_id"]).reset_index(drop=True)
    assert (manifest_df["partition"] == "UNASSIGNED").sum() == 0, "Unassigned subjects found!"
    assert manifest_df["subject_id"].nunique() == len(manifest_df), "Duplicate subjects in manifest!"
    manifest_df.to_csv(out_csv, index=False)
    return sha256_file(out_csv)


def load_unified_visits(cfg: dict, use_v2: bool = False) -> pd.DataFrame:
    pq = Path(cfg["paths"]["parquet_v2"] if use_v2 else cfg["paths"]["parquet_v1"])
    df = pd.read_parquet(pq)
    if "MMSCORE" in df.columns:
        if "MMSE" in df.columns:
            df["MMSE"] = df["MMSCORE"].fillna(df["MMSE"])
        else:
            df["MMSE"] = df["MMSCORE"]
        df = df.drop(columns=["MMSCORE"])
    return df


def get_time_axis_df(df_raw: pd.DataFrame) -> pd.DataFrame:
    df = df_raw[df_raw["exclude_time_axis"] == 0].copy()
    df = df.dropna(subset=["DIAGNOSIS"]).copy()
    df["DX_label"] = df["DIAGNOSIS"].astype(int) - 1  # 0=CN, 1=MCI, 2=AD
    for col in ["MMSE", "CDGLOBAL", "TOTSCORE"]:
        if f"{col}_obs" not in df.columns:
            df[f"{col}_obs"] = df[col].notna().astype(int)
    return df
