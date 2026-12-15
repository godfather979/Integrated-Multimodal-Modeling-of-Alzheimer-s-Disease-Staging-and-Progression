"""
04_apoe_validation/run.py
========================
Read-only audit (ZERO retraining, NEVER touches paper/):
  Part 1: Re-tests all cohorts/subsets for 12.9% / 18.4% / 11.2%, and pinpoints exact 12 rows (18,021 vs 18,009).
  Part 2: Full APOE parsing audit (every distinct genotype string, wrong counts by split & DX,
          verification of which column reached saved .cbm models, and zero-retrain impact on
          Macro-F1, MAE, and AUROC with cluster-bootstrap CIs & permutation p).
  Also exports aggregate-only corrected baseline-participant APOE stats for Fig 3 Panel d!
"""

from __future__ import annotations
import json
import re
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, mean_absolute_error, roc_auc_score

E00D_DIR = Path(__file__).resolve().parent
EXP_DIR = E00D_DIR.parent
RESULTS_DIR = E00D_DIR / "results"
E00B_RESULTS = EXP_DIR / "02_sequential_evaluation" / "results"
sys.path.insert(0, str(EXP_DIR))

from common.loaders import (
    get_time_axis_df,
    import_twin_constants,
    load_and_verify_splits,
    load_config,
    load_unified_visits,
)
from common.metrics import (
    cluster_bootstrap_ci,
    cluster_bootstrap_macro_f1_fast,
    cluster_bootstrap_mae_fast,
    compute_multiclass_ece,
    paired_cluster_bootstrap_and_perm,
    softmax,
)
from 01_cohort_freeze.run import build_anchors_with_history
from 02_sequential_evaluation.run import paired_cluster_auroc_diff


def buggy_genotype_to_apoe4_count(geno) -> float:
    """Exact copy of server/ml/twin/data_build.py lines 101-109."""
    if pd.isna(geno):
        return np.nan
    parts = str(geno).replace(",", "/").split("/")
    try:
        return float(sum(1 for a in parts if a.strip() == "4"))
    except Exception:
        return np.nan


def true_genotype_to_apoe4_count(geno) -> float:
    """Correct parser handling '/', '_', ',', whitespace; returns NaN for empty/invalid."""
    if pd.isna(geno):
        return np.nan
    s = str(geno).strip()
    if s == "" or s.lower() in {"nan", "none", "unknown", "na", "null"}:
        return np.nan
    tokens = [t.strip() for t in re.split(r"[,/_|\s-]+", s) if t.strip() != ""]
    if not tokens:
        return np.nan
    if not all(t in {"2", "3", "4"} for t in tokens):
        return np.nan
    return float(sum(1 for t in tokens if t == "4"))


def cluster_swap_perm_macro_f1(sids, y_true, pred_a, pred_b, n_boot=1000, n_perm=10000, seed=42):
    unique_sids = np.unique(sids)
    n_subs = len(unique_sids)
    cms_a = np.zeros((n_subs, 3, 3), dtype=np.int64)
    cms_b = np.zeros((n_subs, 3, 3), dtype=np.int64)
    for k, s in enumerate(unique_sids):
        idx = np.where(sids == s)[0]
        for yt, pa, pb in zip(y_true[idx], pred_a[idx], pred_b[idx]):
            cms_a[k, int(yt), int(pa)] += 1
            cms_b[k, int(yt), int(pb)] += 1

    def f1_cm(cm):
        tp = np.diag(cm).astype(float)
        fp = cm.sum(axis=0) - tp
        fn = cm.sum(axis=1) - tp
        d = 2 * tp + fp + fn
        return float(np.mean(np.where(d > 0, 2 * tp / np.maximum(d, 1e-12), 0.0)))

    obs_d = f1_cm(cms_b.sum(axis=0)) - f1_cm(cms_a.sum(axis=0))
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        dr = rng.integers(0, n_subs, size=n_subs)
        ca, cb = cms_a[dr].sum(axis=0), cms_b[dr].sum(axis=0)
        if np.any(ca.sum(axis=1) == 0):
            continue
        boots.append(f1_cm(cb) - f1_cm(ca))
    lo, hi = np.percentile(boots, [2.5, 97.5]) if boots else (obs_d, obs_d)

    diff_cms = cms_b - cms_a
    tot_sum = (cms_a + cms_b).sum(axis=0)
    ge = 0
    for start in range(0, n_perm, 500):
        bs = min(500, n_perm - start)
        signs = rng.choice([-1, 1], size=(bs, n_subs, 1, 1))
        d_mat = (signs * diff_cms[None, :, :, :]).sum(axis=1)
        ca_p = (tot_sum[None, :, :] - d_mat) // 2
        cb_p = (tot_sum[None, :, :] + d_mat) // 2
        for j in range(bs):
            if abs(f1_cm(cb_p[j]) - f1_cm(ca_p[j])) >= abs(obs_d) - 1e-12:
                ge += 1
    return float(obs_d), float(lo), float(hi), float((ge + 1) / (n_perm + 1))


def build_anc_with_history(df_split: pd.DataFrame, h: int, tol: int = 3) -> pd.DataFrame:
    """Matches exp10_progression.py / 01_cohort_freeze anchor construction using df_split['apoe4_count']."""
    rows = []
    for sid, grp in df_split.sort_values("visit_month").groupby("subject_id"):
        grp = grp.dropna(subset=["visit_month"]).reset_index(drop=True)
        for i in range(len(grp)):
            anc = grp.iloc[i]
            obs_targets = sum(pd.notna(anc.get(c, np.nan)) for c in ["MMSE", "CDGLOBAL", "TOTSCORE"])
            if obs_targets < 1:
                continue
            tm = float(anc["visit_month"]) + h
            diffs = (grp["visit_month"] - tm).abs()
            cands = grp[(grp["visit_month"] > anc["visit_month"]) & (diffs <= tol)]
            if cands.empty:
                continue
            fut = cands.loc[diffs[cands.index].idxmin()]
            hist = grp.iloc[:i]
            row = {
                "subject_id": sid,
                "anchor_month": float(anc["visit_month"]),
                "horizon": int(h),
                "anchor_dx": int(anc["DIAGNOSIS"]),
                "future_dx": int(fut["DIAGNOSIS"]),
                "converted": int(int(fut["DIAGNOSIS"]) > int(anc["DIAGNOSIS"])),
                "converted_ad": int(int(fut["DIAGNOSIS"]) == 3),
                "n_prior_visits": int(i),
                "anchor_entry_age": float(anc["entry_age"]) if pd.notna(anc.get("entry_age")) else np.nan,
                "anchor_sex": float(anc["sex"]) if pd.notna(anc.get("sex")) else np.nan,
                "anchor_edu": float(anc["education_years"]) if pd.notna(anc.get("education_years")) else np.nan,
                "anchor_apoe4": float(anc["apoe4_count"]) if pd.notna(anc.get("apoe4_count")) else np.nan,
            }
            for col in ["MMSE", "CDGLOBAL", "CDRSB", "TOTSCORE", "FAQTOTAL", "MOCA"]:
                row[f"anchor_{col}"] = float(anc[col]) if pd.notna(anc.get(col)) else np.nan
            # Follow exp10_progression feat list
            for col in ["ABETA", "TAU", "PTAU", "hippo_combined_norm", "lateral_ventricle_combined_norm", "whole_brain_norm"]:
                row[f"anchor_{col}"] = float(anc[col]) if pd.notna(anc.get(col)) else np.nan
            for col in ["MMSE", "CDGLOBAL", "TOTSCORE"]:
                row[f"future_{col}"] = float(fut[col]) if pd.notna(fut.get(col)) else np.nan
                vh = hist.dropna(subset=[col])
                if not vh.empty:
                    prev = vh.iloc[-1]
                    dt = float(anc["visit_month"]) - float(prev["visit_month"])
                    slope = (float(anc[col]) - float(prev[col])) / dt if (dt > 0 and pd.notna(anc.get(col))) else np.nan
                    row[f"prev_{col}"] = float(prev[col])
                    row[f"slope_{col}"] = slope
                    row[f"delta_last_{col}"] = float(anc[col]) - float(prev[col]) if pd.notna(anc.get(col)) else np.nan
                else:
                    row[f"prev_{col}"] = np.nan
                    row[f"slope_{col}"] = np.nan
                    row[f"delta_last_{col}"] = np.nan
            # baseline DX
            row["bl_dx"] = float(grp.iloc[0]["DIAGNOSIS"])
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    repo_root = Path(cfg["paths"]["repo_root"])
    FEATURE_TIERS, _, _, _ = import_twin_constants(cfg)
    splits, _ = load_and_verify_splits(cfg)
    seed = int(cfg["seed"])
    n_boot = int(cfg["n_bootstrap"])
    n_perm = int(cfg["n_permutations"])

    df_orig = pd.read_parquet(Path(cfg["paths"]["parquet_v1"]))
    df_filt_raw = df_orig[(df_orig["exclude_time_axis"] == 0) & df_orig["DIAGNOSIS"].notna()].copy()

    # =========================================================================
    # PART 1: Trace Cohort Mismatches & 18,021 vs 18,009
    # =========================================================================
    print("[Part 1] Cohort subset checks & 18,021 vs 18,009 transition diff ...")
    cohort_checks = []
    subsets = [
        ("raw_parquet_22168", df_orig),
        ("exclude_time_axis_0_all", df_orig[df_orig["exclude_time_axis"] == 0]),
        ("filtered_time_axis_dx_21055", df_filt_raw),
        ("filtered_with_visit_month_21043", df_filt_raw.dropna(subset=["visit_month"])),
        ("in_4visit_window_1", df_orig[df_orig["in_4visit_window"] == 1]),
    ]
    for sname, sdf in subsets:
        vc = sdf.groupby("subject_id").size()
        ds = sdf.dropna(subset=["visit_month"]).sort_values(["subject_id", "visit_month"])
        dts = ds.groupby("subject_id")["visit_month"].diff().dropna()
        cohort_checks.append({
            "subset": sname,
            "n_rows": int(len(sdf)),
            "n_subjects": int(sdf["subject_id"].nunique()),
            "vc_1_count": int((vc == 1).sum()),
            "vc_1_pct": round(float((vc == 1).mean() * 100), 2),
            "vc_2_3_count": int(((vc >= 2) & (vc <= 3)).sum()),
            "vc_4_6_count": int(((vc >= 4) & (vc <= 6)).sum()),
            "vc_7_10_count": int(((vc >= 7) & (vc <= 10)).sum()),
            "vc_gt10_count": int((vc > 10).sum()),
            "vc_gt10_pct": round(float((vc > 10).mean() * 100), 2),
            "vc_median": float(vc.median()),
            "vc_mean": round(float(vc.mean()), 2),
            "vc_sd": round(float(vc.std(ddof=1)), 2),
            "n_intervals": int(len(dts)),
            "dt_gt24_count": int((dts > 24).sum()),
            "dt_gt24_pct": round(float((dts > 24).mean() * 100), 2),
        })
    pd.DataFrame(cohort_checks).to_csv(RESULTS_DIR / "cohort_subset_audit.csv", index=False)

    # Pinpoint the exact 12 rows making 21,055 - 3,034 = 18,021 vs 18,009 valid visit_month transitions
    nan_vm = df_filt_raw[df_filt_raw["visit_month"].isna()]
    nan_vm_summary = {
        "n_rows_filtered": int(len(df_filt_raw)),
        "n_subjects_filtered": int(df_filt_raw["subject_id"].nunique()),
        "theoretical_consecutive_pairs_minus_subjects": int(len(df_filt_raw) - df_filt_raw["subject_id"].nunique()),
        "n_nan_visit_month_in_filtered": int(len(nan_vm)),
        "n_distinct_subjects_with_nan_vm": int(nan_vm["subject_id"].nunique()),
        "visit_codes_in_nan_vm": {str(k): int(v) for k, v in nan_vm["visit"].value_counts(dropna=False).to_dict().items()},
        "dx_counts_in_nan_vm": {str(int(k)): int(v) for k, v in nan_vm["DIAGNOSIS"].value_counts().to_dict().items()},
        "actual_valid_intervals": 18009,
    }
    print(f"  nan_visit_month in filtered 21,055: N={len(nan_vm)} rows across {nan_vm['subject_id'].nunique()} subjects (visit codes={nan_vm_summary['visit_codes_in_nan_vm']})")

    # =========================================================================
    # PART 2a & 2b: APOE Parsing Audit & Corruption Breakdown
    # =========================================================================
    print("\n[Part 2a/2b] APOE genotype string audit & corruption breakdown ...")
    apoe1 = pd.read_csv(repo_root / "server/data/All_Subjects_APOERES_fixed_simple.csv", low_memory=False)
    apoe2 = pd.read_csv(repo_root / "server/data/All_Subjects_APOERES_30Dec2025.csv", low_memory=False)
    adni = pd.read_csv(repo_root / "server/data/ADNIMERGE_13Aug2025.csv", low_memory=False, usecols=["PTID", "APOE4"])
    adni_map = adni.dropna(subset=["APOE4"]).drop_duplicates("PTID").set_index("PTID")["APOE4"].to_dict()

    # Reconstruct exact merged raw GENOTYPE across files + inspect distinct strings
    g_series = df_orig["GENOTYPE"] if "GENOTYPE" in df_orig.columns else pd.Series(dtype=object)
    ap1_sub = apoe1.drop_duplicates("PTID")[["PTID", "GENOTYPE"]].rename(columns={"GENOTYPE": "G1"})
    ap2_sub = apoe2.drop_duplicates("PTID")[["PTID", "GENOTYPE"]].rename(columns={"GENOTYPE": "G2"})
    m_ap = ap1_sub.merge(ap2_sub, on="PTID", how="outer")
    m_ap["G_merged"] = m_ap["G1"].fillna(m_ap["G2"])

    raw_rows = []
    all_raw_strs = pd.concat([
        apoe1["GENOTYPE"].astype(object),
        apoe2["GENOTYPE"].astype(object),
        g_series.astype(object),
    ], ignore_index=True)

    # Distinct GENOTYPE strings in unified_visits_filtered vs source files
    vc_orig_g = df_filt_raw["GENOTYPE"].value_counts(dropna=False).to_dict() if "GENOTYPE" in df_filt_raw.columns else {}
    vc_ap1_g = apoe1["GENOTYPE"].value_counts(dropna=False).to_dict()
    vc_ap2_g = apoe2["GENOTYPE"].value_counts(dropna=False).to_dict()
    unique_g_vals = sorted(set(list(vc_ap1_g.keys()) + list(vc_ap2_g.keys()) + list(vc_orig_g.keys())), key=lambda x: str(x))

    for gval in unique_g_vals:
        buggy = buggy_genotype_to_apoe4_count(gval)
        corr = true_genotype_to_apoe4_count(gval)
        mismatch = not (
            (pd.isna(buggy) and pd.isna(corr))
            or (pd.notna(buggy) and pd.notna(corr) and buggy == corr)
        )
        raw_rows.append({
            "raw_genotype": "<NaN>" if pd.isna(gval) else repr(str(gval)),
            "in_fixed_simple_rows": int(vc_ap1_g.get(gval, 0)),
            "in_30Dec2025_rows": int(vc_ap2_g.get(gval, 0)),
            "in_filtered_21055_consultations": int(vc_orig_g.get(gval, 0)),
            "buggy_parsed_count": "NaN" if pd.isna(buggy) else str(int(buggy)),
            "true_e4_allele_count": "NaN" if pd.isna(corr) else str(int(corr)),
            "disagrees": bool(mismatch),
        })
    pd.DataFrame(raw_rows).to_csv(RESULTS_DIR / "apoe_parsing_table.csv", index=False)

    # Compute exact corrected apoe4_count on unified_visits.parquet (replicating fallback to ADNIMERGE APOE4)
    df_orig["true_from_geno"] = df_orig["GENOTYPE"].apply(true_genotype_to_apoe4_count)
    df_orig["apoe4_count_corrected"] = df_orig["true_from_geno"].fillna(df_orig["APOE4"])

    # Compare stored apoe4_count vs apoe4_count_corrected
    sid_to_split = {s: k for k, sids in splits.items() for s in sids}
    df_orig["split"] = df_orig["subject_id"].map(sid_to_split)
    df_filt = df_orig[(df_orig["exclude_time_axis"] == 0) & df_orig["DIAGNOSIS"].notna()].copy()

    def is_wrong(stored, corr):
        s_na, c_na = pd.isna(stored), pd.isna(corr)
        return (~s_na & ~c_na & (stored != corr)) | (s_na != c_na)

    df_filt["apoe_wrong"] = is_wrong(df_filt["apoe4_count"], df_filt["apoe4_count_corrected"])
    df_orig["apoe_wrong"] = is_wrong(df_orig["apoe4_count"], df_orig["apoe4_count_corrected"])

    # Subject baseline DX + participant-level wrong flag
    df_filt_sorted = df_filt.sort_values(["subject_id", "visit_month"])
    subj_bl = df_filt_sorted.groupby("subject_id", as_index=False).first()[
        ["subject_id", "split", "DIAGNOSIS", "GENOTYPE", "APOE4", "apoe4_count", "apoe4_count_corrected", "apoe_wrong"]
    ].rename(columns={"DIAGNOSIS": "bl_dx"})
    subj_bl["e4_carrier_corrected"] = (subj_bl["apoe4_count_corrected"] >= 1).astype(float)
    subj_bl.loc[subj_bl["apoe4_count_corrected"].isna(), "e4_carrier_corrected"] = np.nan

    breakdown_rows = []
    # Overall & per split
    for sp in ["ALL", "train", "val", "test"]:
        d_c = df_filt if sp == "ALL" else df_filt[df_filt["split"] == sp]
        d_r = df_orig if sp == "ALL" else df_orig[df_orig["split"] == sp]
        s_df = subj_bl if sp == "ALL" else subj_bl[subj_bl["split"] == sp]
        breakdown_rows.append({
            "strat_type": "split", "stratum": sp,
            "raw_visits_total": int(len(d_r)), "raw_visits_wrong": int(d_r["apoe_wrong"].sum()),
            "filtered_visits_total": int(len(d_c)), "filtered_visits_wrong": int(d_c["apoe_wrong"].sum()),
            "filtered_visits_wrong_pct": round(float(d_c["apoe_wrong"].mean() * 100), 2),
            "participants_total": int(len(s_df)), "participants_wrong": int(s_df["apoe_wrong"].sum()),
            "participants_wrong_pct": round(float(s_df["apoe_wrong"].mean() * 100), 2),
            "obs_corr_e4_subj_n": int(s_df["apoe4_count_corrected"].notna().sum()),
            "missing_corr_e4_subj_n": int(s_df["apoe4_count_corrected"].isna().sum()),
        })
    # By consultation DX & baseline participant DX
    for dx_code, dx_lbl in [(1, "CN"), (2, "MCI"), (3, "AD")]:
        d_c = df_filt[df_filt["DIAGNOSIS"] == dx_code]
        d_r = df_orig[df_orig["DIAGNOSIS"] == dx_code]
        s_df = subj_bl[subj_bl["bl_dx"] == dx_code]
        breakdown_rows.append({
            "strat_type": "diagnosis", "stratum": dx_lbl,
            "raw_visits_total": int(len(d_r)), "raw_visits_wrong": int(d_r["apoe_wrong"].sum()),
            "filtered_visits_total": int(len(d_c)), "filtered_visits_wrong": int(d_c["apoe_wrong"].sum()),
            "filtered_visits_wrong_pct": round(float(d_c["apoe_wrong"].mean() * 100), 2),
            "participants_total": int(len(s_df)), "participants_wrong": int(s_df["apoe_wrong"].sum()),
            "participants_wrong_pct": round(float(s_df["apoe_wrong"].mean() * 100), 2),
            "obs_corr_e4_subj_n": int(s_df["apoe4_count_corrected"].notna().sum()),
            "missing_corr_e4_subj_n": int(s_df["apoe4_count_corrected"].isna().sum()),
        })
    pd.DataFrame(breakdown_rows).to_csv(RESULTS_DIR / "apoe_corruption_breakdown.csv", index=False)

    # Save baseline participant corrected APOE aggregate stats for Fig 3 Panel d (NO participant IDs!)
    fig3_d_rows = []
    for dx_code, dx_lbl in [(1, "CN"), (2, "MCI"), (3, "AD")]:
        s_all = subj_bl[subj_bl["bl_dx"] == dx_code]
        s_obs = s_all[s_all["apoe4_count_corrected"].notna()]
        rng = np.random.default_rng(seed)
        vals = s_obs["e4_carrier_corrected"].values.astype(float)
        n_obs = len(vals)
        pt = float(vals.mean() * 100.0)
        boots = np.array([vals[rng.integers(0, n_obs, size=n_obs)].mean() * 100.0 for _ in range(n_boot)])
        lo, hi = np.percentile(boots, [2.5, 97.5])
        fig3_d_rows.append({
            "dx": dx_lbl,
            "n_participants_total": int(len(s_all)),
            "n_participants_observed_geno": int(n_obs),
            "n_participants_missing_geno": int(s_all["apoe4_count_corrected"].isna().sum()),
            "n_carriers": int(vals.sum()),
            "carrier_pct": round(pt, 2),
            "ci_lo_pct": round(float(lo), 2),
            "ci_hi_pct": round(float(hi), 2),
        })
    pd.DataFrame(fig3_d_rows).to_csv(RESULTS_DIR / "fig3_panel_d_baseline_apoe.csv", index=False)
    print("  Baseline participant APOE4 (corrected, observed):")
    for r in fig3_d_rows:
        print(f"    {r['dx']}: {r['carrier_pct']:.1f}% [{r['ci_lo_pct']:.1f}, {r['ci_hi_pct']:.1f}] (n={r['n_participants_observed_geno']}, missing={r['n_participants_missing_geno']})")

    # =========================================================================
    # PART 2c: Check Which Column Reached Saved Models (Feature Matrices & .cbm Trees)
    # =========================================================================
    print("\n[Part 2c] Inspecting saved .cbm feature names & split trees for apoe4_count usage ...")
    weights_dir = Path(cfg["paths"]["weights_dir"])
    e00b_w = EXP_DIR / "cached_predictions" / "e00b_weights"
    model_checks = [
        ("ModelA_unified", weights_dir / "stager_model.cbm", "clf"),
        ("ModelA_v2", weights_dir / "stager_model_v2.cbm", "clf"),
        ("ModelA_T1", repo_root / "research_paper/validation/stager_T1.cbm", "clf"),
        ("ModelA_T1b", repo_root / "research_paper/validation/stager_T1b.cbm", "clf"),
        ("ModelA_T2a", e00b_w / "stager_tier_specific_T2a.cbm", "clf"),
        ("ModelA_T2b", e00b_w / "stager_tier_specific_T2b.cbm", "clf"),
        ("ModelA_T3", e00b_w / "stager_tier_specific_T3.cbm", "clf"),
        ("ModelA_T4", e00b_w / "stager_tier_specific_T4.cbm", "clf"),
    ]
    for h in [6, 12, 24]:
        for t in ["MMSE", "CDGLOBAL", "TOTSCORE", "conv"]:
            model_checks.append((f"ModelB_{t}_{h}m", weights_dir / f"progression_gbm_{t}_{h}m.cbm", "clf" if t == "conv" else "reg"))
        model_checks.append((f"Conv_AD_MCI_{h}m", e00b_w / f"conv_ad_only_mci_{h}m.cbm", "clf"))
        model_checks.append((f"Conv_AD_CN_MCI_{h}m", e00b_w / f"conv_ad_only_cn_mci_{h}m.cbm", "clf"))

    apoe_col_usage = []
    with tempfile.TemporaryDirectory() as tmpd:
        for name, mpath, kind in model_checks:
            m = CatBoostClassifier() if kind == "clf" else CatBoostRegressor()
            m.load_model(str(mpath))
            fnames = list(m.feature_names_)
            ap_cols = [c for c in fnames if "apoe" in c.lower()]
            n_splits_on_apoe = 0
            if ap_cols:
                # Save JSON model dump cleanly into temp dir to count actual oblivious tree splits using apoe4_count
                jpath = Path(tmpd) / f"{name}.json"
                m.save_model(str(jpath), format="json")
                mj = json.loads(jpath.read_text(encoding="utf-8"))
                ap_idxs = {fnames.index(c) for c in ap_cols}
                for tree in mj.get("oblivious_trees", []):
                    for sp in tree.get("splits", []):
                        if sp.get("float_feature_index") in ap_idxs or sp.get("feature_index") in ap_idxs:
                            n_splits_on_apoe += 1
            apoe_col_usage.append({
                "model": name, "n_features": len(fnames), "apoe_feature_names": ",".join(ap_cols),
                "tree_count": int(m.tree_count_), "splits_using_apoe_feature": int(n_splits_on_apoe),
            })
            print(f"  {name:<18} | feats={len(fnames):2d} | apoe_col={ap_cols} | trees={m.tree_count_:3d} | splits_on_apoe={n_splits_on_apoe:3d}")
    pd.DataFrame(apoe_col_usage).to_csv(RESULTS_DIR / "model_apoe_tree_splits.csv", index=False)

    # =========================================================================
    # PART 2d: Zero-Retrain Re-Evaluation with Corrected apoe4_count
    # =========================================================================
    print("\n[Part 2d] Re-evaluating frozen models (NO RETRAINING) with corrected apoe4_count ...")
    df_time_buggy = get_time_axis_df(load_unified_visits(cfg, use_v2=False))
    # Inject exact corrected apoe4_count by (subject_id, visit) into df_time_corr
    corr_map = df_orig.set_index(["subject_id", "visit"])["apoe4_count_corrected"]
    df_time_corr = df_time_buggy.copy()
    # Safe index match handling any duplicate/NaN visit keys via positional match on filtered indices
    df_time_corr["apoe4_count"] = df_orig.loc[df_time_corr.index, "apoe4_count_corrected"].values

    te_bug = df_time_buggy[df_time_buggy["subject_id"].isin(splits["test"])].copy().reset_index(drop=True)
    te_cor = df_time_corr[df_time_corr["subject_id"].isin(splits["test"])].copy().reset_index(drop=True)
    va_bug = df_time_buggy[df_time_buggy["subject_id"].isin(splits["val"])].copy().reset_index(drop=True)
    assert len(te_bug) == len(te_cor) and (te_bug["subject_id"].values == te_cor["subject_id"].values).all()

    impact_rows = []
    # 1. Staging (Tier-Specific T1..T4 + Unified T2a..T4)
    y_te = te_bug["DX_label"].values
    s_te = te_bug["subject_id"].values
    e00b_ts = pd.read_csv(E00B_RESULTS / "tier_specific_vs_unified.csv").set_index("tier")
    tier_paths = {
        "T1": repo_root / "research_paper/validation/stager_T1.cbm",
        "T1b": repo_root / "research_paper/validation/stager_T1b.cbm",
        "T2a": e00b_w / "stager_tier_specific_T2a.cbm",
        "T2b": e00b_w / "stager_tier_specific_T2b.cbm",
        "T3": e00b_w / "stager_tier_specific_T3.cbm",
        "T4": e00b_w / "stager_tier_specific_T4.cbm",
    }
    for tier in ["T1", "T1b", "T2a", "T2b", "T3", "T4"]:
        clf = CatBoostClassifier()
        clf.load_model(str(tier_paths[tier]))
        fcols = list(clf.feature_names_)
        T_val = float(e00b_ts.loc[tier, "val_temperature"])
        Xb_df = pd.DataFrame({c: (te_bug[c] if c in te_bug.columns else np.nan) for c in fcols}).astype(float)
        Xc_df = pd.DataFrame({c: (te_cor[c] if c in te_cor.columns else np.nan) for c in fcols}).astype(float)
        p_bug = softmax(clf.predict(Xb_df, prediction_type="RawFormulaVal"), T_val).argmax(axis=1)
        p_cor = softmax(clf.predict(Xc_df, prediction_type="RawFormulaVal"), T_val).argmax(axis=1)
        f1_bug, _, _ = cluster_bootstrap_macro_f1_fast(s_te, y_te, p_bug, n_boot=n_boot, seed=seed)
        f1_cor, _, _ = cluster_bootstrap_macro_f1_fast(s_te, y_te, p_cor, n_boot=n_boot, seed=seed)
        d, lo, hi, pv = cluster_swap_perm_macro_f1(s_te, y_te, p_bug, p_cor, n_boot=n_boot, n_perm=n_perm, seed=seed)
        frac_diff = float(np.mean(p_bug != p_cor) * 100.0)
        impact_rows.append({
            "family": "Staging_TierSpecific", "model": f"{tier}_specific", "metric": "Macro-F1",
            "n_units": len(te_bug), "n_subjects": int(te_bug["subject_id"].nunique()),
            "orig_corrupted": round(f1_bug, 4), "corrected_apoe": round(f1_cor, 4),
            "delta_corr_minus_orig": round(d, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
            "p_perm": round(pv, 5), "pct_preds_changed": round(frac_diff, 2),
        })
        print(f"  Staging {tier}_specific | F1: {f1_bug:.4f} -> {f1_cor:.4f} (delta={d:+.4f} [{lo:+.4f},{hi:+.4f}], p={pv:.4f}, {frac_diff:.2f}% changed)")

    # Unified stager_model.cbm at T2b & T4
    st_uni = CatBoostClassifier()
    st_uni.load_model(str(weights_dir / "stager_model.cbm"))
    uni_meta = json.load(open(weights_dir / "stager_meta.json", "r", encoding="utf-8"))
    T_uni = float(uni_meta["temperature"])
    u_feats = list(uni_meta["feature_list"])
    for tier in ["T2b", "T4"]:
        allowed = set(FEATURE_TIERS[tier])
        Xb = pd.DataFrame({c: (te_bug[c] if c in te_bug.columns and c in allowed else np.nan) for c in u_feats}).astype(float)
        Xc = pd.DataFrame({c: (te_cor[c] if c in te_cor.columns and c in allowed else np.nan) for c in u_feats}).astype(float)
        pb = softmax(st_uni.predict(Xb, prediction_type="RawFormulaVal"), T_uni).argmax(axis=1)
        pc = softmax(st_uni.predict(Xc, prediction_type="RawFormulaVal"), T_uni).argmax(axis=1)
        f1_b = float(f1_score(y_te, pb, average="macro", zero_division=0))
        f1_c = float(f1_score(y_te, pc, average="macro", zero_division=0))
        d, lo, hi, pv = cluster_swap_perm_macro_f1(s_te, y_te, pb, pc, n_boot=n_boot, n_perm=n_perm, seed=seed)
        impact_rows.append({
            "family": "Staging_Unified", "model": f"stager_model_{tier}", "metric": "Macro-F1",
            "n_units": len(te_bug), "n_subjects": int(te_bug["subject_id"].nunique()),
            "orig_corrupted": round(f1_b, 4), "corrected_apoe": round(f1_c, 4),
            "delta_corr_minus_orig": round(d, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
            "p_perm": round(pv, 5), "pct_preds_changed": round(float(np.mean(pb != pc) * 100.0), 2),
        })

    # 2. Forecasting Regressors & Conversion Classifiers (exact 01_cohort_freeze build_anchors_with_history)
    t2b_cols = [c if c != "MMSCORE" else "MMSE" for c in FEATURE_TIERS["T2b"]]
    for h in [6, 12, 24]:
        ab = build_anchors_with_history(te_bug, h, t2b_cols, cfg["horizon_tolerance_months"])
        ac = build_anchors_with_history(te_cor, h, t2b_cols, cfg["horizon_tolerance_months"])
        assert len(ab) == len(ac) and (ab["subject_id"].values == ac["subject_id"].values).all()

        for target in ["MMSE", "CDGLOBAL", "TOTSCORE"]:
            vb = ab.dropna(subset=[f"future_{target}", f"anchor_{target}"]).reset_index(drop=True)
            vc = ac.dropna(subset=[f"future_{target}", f"anchor_{target}"]).reset_index(drop=True)
            reg = CatBoostRegressor()
            reg.load_model(str(weights_dir / f"progression_gbm_{target}_{h}m.cbm"))
            fc = list(reg.feature_names_)
            eb = np.abs(vb[f"future_{target}"].values - reg.predict(vb[fc].astype(float)))
            ec = np.abs(vc[f"future_{target}"].values - reg.predict(vc[fc].astype(float)))
            res = paired_cluster_bootstrap_and_perm(
                vb["subject_id"].values,
                lambda idx: float(np.mean(ec[idx] - eb[idx])),
                row_loss_a=eb,
                row_loss_b=ec,
                n_boot=n_boot, n_perm=n_perm, seed=seed,
            )
            pct_chg = float(np.mean(eb != ec) * 100.0)
            impact_rows.append({
                "family": "Forecasting_MAE", "model": f"ModelB_{target}_{h}m", "metric": "MAE",
                "n_units": len(vb), "n_subjects": int(vb["subject_id"].nunique()),
                "orig_corrupted": round(float(eb.mean()), 4), "corrected_apoe": round(float(ec.mean()), 4),
                "delta_corr_minus_orig": round(res["delta"], 4), "ci_lo": round(res["ci_lo"], 4), "ci_hi": round(res["ci_hi"], 4),
                "p_perm": round(res["p_perm"], 5), "pct_preds_changed": round(pct_chg, 2),
            })
            print(f"  Forecast {target}@{h}m | MAE: {eb.mean():.4f} -> {ec.mean():.4f} (delta={res['delta']:+.4f}, p={res['p_perm']:.4f}, {pct_chg:.2f}% changed)")

        ab["converted_ad"] = (ab["future_dx"] == 3).astype(int)
        ac["converted_ad"] = (ac["future_dx"] == 3).astype(int)
        conv_specs = [
            ("iii_AD_only_MCI", e00b_w / f"conv_ad_only_mci_{h}m.cbm", ab["anchor_dx"] == 2, "converted_ad"),
            ("ii_AD_only_CN_MCI", e00b_w / f"conv_ad_only_cn_mci_{h}m.cbm", ab["anchor_dx"] < 3, "converted_ad"),
            ("i_any_worsening_CN_MCI", weights_dir / f"progression_gbm_conv_{h}m.cbm", ab["anchor_dx"] < 3, "converted"),
        ]
        for cname, cpath, mask, ycol in conv_specs:
            vb = ab[mask].dropna(subset=["anchor_dx", "anchor_MMSE", ycol]).reset_index(drop=True)
            vc = ac[mask].dropna(subset=["anchor_dx", "anchor_MMSE", ycol]).reset_index(drop=True)
            clf_c = CatBoostClassifier()
            clf_c.load_model(str(cpath))
            fc = list(clf_c.feature_names_)
            pb = clf_c.predict_proba(vb[fc].astype(float))[:, 1]
            pc = clf_c.predict_proba(vc[fc].astype(float))[:, 1]
            yt = vb[ycol].values.astype(int)
            res = paired_cluster_auroc_diff(vb["subject_id"].values, yt, pb, pc, n_boot=n_boot, n_perm=n_perm, seed=seed)
            pct_chg = float(np.mean(pb != pc) * 100.0)
            auc_b, auc_c = float(roc_auc_score(yt, pb)), float(roc_auc_score(yt, pc))
            impact_rows.append({
                "family": "Conversion_AUROC", "model": f"{cname}_{h}m", "metric": "AUROC",
                "n_units": len(vb), "n_subjects": int(vb["subject_id"].nunique()),
                "orig_corrupted": round(auc_b, 4),
                "corrected_apoe": round(auc_c, 4),
                "delta_corr_minus_orig": round(res["delta"], 4), "ci_lo": round(res["ci_lo"], 4), "ci_hi": round(res["ci_hi"], 4),
                "p_perm": round(res["p_perm"], 5), "pct_preds_changed": round(pct_chg, 2),
            })
            print(f"  Conversion {cname}@{h}m | AUROC: {auc_b:.4f} -> {auc_c:.4f} (delta={res['delta']:+.4f} [{res['ci_lo']:+.4f},{res['ci_hi']:+.4f}], p={res['p_perm']:.4f}, {pct_chg:.2f}% changed)")

    pd.DataFrame(impact_rows).to_csv(RESULTS_DIR / "e00d_reeval_impact.csv", index=False)
    with open(RESULTS_DIR / "nan_visit_month_summary.json", "w", encoding="utf-8") as f:
        json.dump(nan_vm_summary, f, indent=2)
    print(f"[COMPLETE] 04_apoe_validation saved all CSV/JSON artifacts in {RESULTS_DIR}")


if __name__ == "__main__":
    main()
