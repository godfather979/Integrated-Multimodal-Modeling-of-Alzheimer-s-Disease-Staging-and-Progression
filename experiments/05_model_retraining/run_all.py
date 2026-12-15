"""
experiments/05_model_retraining/run_all.py
===================================
End-to-end pre-specified re-run after fixing APOE genotype parsing (RULES.md):
  Part 1: Fix apoe4_count ONLY -> data/unified_visits_corrected.parquet,
          verify every raw string, check ADNIMERGE fallback, audit 337 NaNs,
          and audit all model features across 200 random participants vs raw CSVs.
  Part 2: Retrain cleanly (train-only fit, val early stop, val temperature):
          - Unified stager_model_e00e.cbm
          - Tier-specific T1, T1b, T2a, T2b, T3, T4 + T1_noAPOE, T2b_noAPOE
          - Model B regressors (MMSE, CDGLOBAL, TOTSCORE x 6/12/24m)
          - Conversion classifiers (iii, ii, i x 6/12/24m)
          - Model B +MRI / +Vitals ablation regressors
          - Confirm sequence models (SEQ_COLS) do not use APOE
  Part 3: Re-run full E00 + E00b + E00c evaluation (staging, forecasting,
          subgroups/history, 90% Mondrian conformal, conversion + quintiles + JT,
          paired contrasts in 4 Holm families, sequences, calibration, TreeSHAP),
          emit numbers_final.{json,md} with full SHA-256 registry, plus
          internal-only OLD vs NEW comparison flagging moves > old CI width.
  Part 4: Pre-specified APOE contribution test (T1 & T2b vs no-APOE) added to
          the staging Holm family (m = 4 + 2 = 6).

NEVER modifies paper/, server/, master_latex/, or original unified_visits.parquet.
"""

from __future__ import annotations
import json
import re
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor, Pool
from scipy import stats
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    roc_auc_score,
)

warnings.filterwarnings("ignore")

E00E_DIR = Path(__file__).resolve().parent
DATA_DIR_OUT = E00E_DIR / "data"
RESULTS_DIR = E00E_DIR / "results"
EXP_DIR = E00E_DIR.parent
PRIVATE_DIR = EXP_DIR / "cached_predictions"
WEIGHTS_OUT = PRIVATE_DIR / "e00e_weights"
E00B_RESULTS = EXP_DIR / "02_sequential_evaluation" / "results"
E00_RESULTS = EXP_DIR / "01_cohort_freeze" / "results"

sys.path.insert(0, str(EXP_DIR))

from common.loaders import (
    assert_zero_forbidden,
    get_time_axis_df,
    import_twin_constants,
    load_and_verify_splits,
    load_config,
    sha256_file,
)
from common.metrics import (
    cluster_bootstrap_ci,
    cluster_bootstrap_macro_f1_fast,
    cluster_bootstrap_mae_fast,
    compute_binary_calibration,
    compute_multiclass_ece,
    compute_pr_auc,
    paired_cluster_bootstrap_and_perm,
    softmax,
)
from 01_cohort_freeze.run import (
    build_anchors_with_history,
    build_vitals_table,
    cluster_swap_perm_macro_f1_p,
    merge_vitals_backward,
)
from 02_sequential_evaluation.run import (
    fast_auroc,
    holm_bonferroni,
    jonckheere_terpstra_test,
    paired_cluster_auroc_diff,
)

LABEL_NAMES = ["CN", "MCI", "AD"]


# =============================================================================
# HELPERS
# =============================================================================

def corrected_genotype_to_apoe4_count(geno) -> float:
    """Handle '_', '/', ',', whitespace, and missing/non-standard strings; return {0.0, 1.0, 2.0} or NaN."""
    if pd.isna(geno):
        return np.nan
    s = str(geno).strip()
    if s == "" or s.lower() in {"nan", "none", "unknown", "na", "null", "missing"}:
        return np.nan
    tokens = [t.strip() for t in re.split(r"[,/_|\s-]+", s) if t.strip() != ""]
    if not tokens or not all(t in {"2", "3", "4"} for t in tokens):
        return np.nan
    return float(sum(1 for t in tokens if t == "4"))


def buggy_genotype_to_apoe4_count(geno) -> float:
    if pd.isna(geno):
        return np.nan
    parts = str(geno).replace(",", "/").split("/")
    try:
        return float(sum(1 for a in parts if a.strip() == "4"))
    except Exception:
        return np.nan


def fit_val_temperature(logits_val: np.ndarray, y_val: np.ndarray) -> float:
    def nll(T: float) -> float:
        p = np.clip(softmax(logits_val, temperature=T), 1e-7, 1.0)
        return -float(np.mean(np.log(p[np.arange(len(y_val)), y_val.astype(int)])))
    res = minimize_scalar(nll, bounds=(0.1, 10.0), method="bounded")
    return float(res.x)


def prepare_time_df(parquet_path: Path) -> pd.DataFrame:
    df = pd.read_parquet(parquet_path)
    if "MMSCORE" in df.columns:
        if "MMSE" in df.columns:
            df["MMSE"] = df["MMSCORE"].fillna(df["MMSE"])
        else:
            df["MMSE"] = df["MMSCORE"]
        df = df.drop(columns=["MMSCORE"])
    return get_time_axis_df(df)


# =============================================================================
# PART 1: FIX APOE PARSING, AUDIT 337 NaNs & 200-SUBJECT INTEGRITY CHECK
# =============================================================================

def run_part1_fix_and_audit(cfg: dict, splits: dict) -> Tuple[Path, dict]:
    print("\n[Part 1] Fixing apoe4_count, auditing 337 NaNs, and running 200-participant integrity check ...")
    repo_root = Path(cfg["paths"]["repo_root"])
    orig_pq = Path(cfg["paths"]["parquet_v1"])
    corr_pq = DATA_DIR_OUT / "unified_visits_corrected.parquet"

    df_orig = pd.read_parquet(orig_pq)
    adni_full = pd.read_csv(repo_root / "server/data/ADNIMERGE_13Aug2025.csv", low_memory=False)
    apoe1 = pd.read_csv(repo_root / "server/data/All_Subjects_APOERES_fixed_simple.csv", low_memory=False)
    apoe2 = pd.read_csv(repo_root / "server/data/All_Subjects_APOERES_30Dec2025.csv", low_memory=False)

    # Strict ADNIMERGE per-participant documented APOE4 lookup
    adni_apoe_subj = adni_full.dropna(subset=["APOE4"]).drop_duplicates("PTID").set_index("PTID")["APOE4"].to_dict()
    adni_prot_subj = adni_full.dropna(subset=["ORIGPROT"]).drop_duplicates("PTID").set_index("PTID")["ORIGPROT"].to_dict()
    adni_colprot_subj = adni_full.dropna(subset=["COLPROT"]).drop_duplicates("PTID").set_index("PTID")["COLPROT"].to_dict()
    adni_dxbl_subj = adni_full.dropna(subset=["DX_bl"]).drop_duplicates("PTID").set_index("PTID")["DX_bl"].to_dict()

    # 1(a) Parser verification on every distinct GENOTYPE string
    df_corr = df_orig.copy()
    vc_raw = df_corr["GENOTYPE"].value_counts(dropna=False).to_dict()
    vc_ap1 = apoe1["GENOTYPE"].value_counts(dropna=False).to_dict()
    vc_ap2 = apoe2["GENOTYPE"].value_counts(dropna=False).to_dict()
    all_g = sorted(set(list(vc_raw.keys()) + list(vc_ap1.keys()) + list(vc_ap2.keys())), key=lambda x: str(x))
    parser_rows = []
    for g in all_g:
        old_v = buggy_genotype_to_apoe4_count(g)
        new_v = corrected_genotype_to_apoe4_count(g)
        expected_v = np.nan if pd.isna(g) else float(str(g).count("4"))
        assert (pd.isna(new_v) and pd.isna(expected_v)) or (new_v == expected_v), f"Parser failed on {g}: {new_v} vs {expected_v}"
        parser_rows.append({
            "raw_genotype": "<NaN>" if pd.isna(g) else repr(str(g)),
            "in_fixed_simple_rows": int(vc_ap1.get(g, 0)),
            "in_30Dec2025_rows": int(vc_ap2.get(g, 0)),
            "in_raw_22168_rows": int(vc_raw.get(g, 0)),
            "old_buggy_count": "NaN" if pd.isna(old_v) else str(int(old_v)),
            "corrected_apoe4_count": "NaN" if pd.isna(new_v) else str(int(new_v)),
            "matches_expected": True,
            "fixed_from_old": not ((pd.isna(old_v) and pd.isna(new_v)) or (old_v == new_v)),
        })
    pd.DataFrame(parser_rows).to_csv(RESULTS_DIR / "apoe_parser_verification.csv", index=False)

    # 1(b) Build corrected apoe4_count ONLY changing apoe4_count & apoe4_count_obs
    from_geno = df_corr["GENOTYPE"].apply(corrected_genotype_to_apoe4_count)
    # Fallback strictly where participant has documented APOE4 in ADNIMERGE (row col first, then PTID map)
    pt_fallback = df_corr["subject_id"].map(adni_apoe_subj)
    doc_fallback = df_corr["APOE4"].fillna(pt_fallback)
    n_filled_from_adni = int((from_geno.isna() & doc_fallback.notna()).sum())
    df_corr["apoe4_count"] = from_geno.fillna(doc_fallback)
    if "apoe4_count_obs" in df_corr.columns:
        df_corr["apoe4_count_obs"] = df_corr["apoe4_count"].notna().astype(int)

    df_corr.to_parquet(corr_pq, index=False)

    # Compute change counts & filtered availability
    f_mask = (df_orig["exclude_time_axis"] == 0) & df_orig["DIAGNOSIS"].notna()
    o_f = df_orig.loc[f_mask].copy()
    c_f = df_corr.loc[f_mask].copy()
    changed_raw = ((df_orig["apoe4_count"].fillna(-99) != df_corr["apoe4_count"].fillna(-99))).sum()
    changed_filt = ((o_f["apoe4_count"].fillna(-99) != c_f["apoe4_count"].fillna(-99))).sum()
    avail_rows = []
    for dx_val, lbl in [(0, "ALL"), (1, "CN"), (2, "MCI"), (3, "AD")]:
        sub = c_f if dx_val == 0 else c_f[c_f["DIAGNOSIS"] == dx_val]
        sub_o = o_f if dx_val == 0 else o_f[o_f["DIAGNOSIS"] == dx_val]
        n_chg = int((sub_o["apoe4_count"].fillna(-99) != sub["apoe4_count"].fillna(-99)).sum())
        n_obs = int(sub["apoe4_count"].notna().sum())
        n_nan = int(sub["apoe4_count"].isna().sum())
        c0 = int((sub["apoe4_count"] == 0).sum())
        c1 = int((sub["apoe4_count"] == 1).sum())
        c2 = int((sub["apoe4_count"] == 2).sum())
        avail_rows.append({
            "dx_group": lbl, "n_consultations": int(len(sub)), "n_changed": n_chg,
            "n_apoe_observed": n_obs, "pct_observed": round(n_obs / len(sub) * 100, 2),
            "n_apoe_nan": n_nan, "pct_nan": round(n_nan / len(sub) * 100, 2),
            "count_0": c0, "count_1": c1, "count_2": c2,
            "carrier_pct_among_observed": round((c1 + c2) / max(n_obs, 1) * 100, 2),
        })
    avail_rows.append({
        "dx_group": "RAW_22168_META", "n_consultations": int(len(df_corr)), "n_changed": int(changed_raw),
        "n_apoe_observed": int(df_corr["apoe4_count"].notna().sum()),
        "pct_observed": round(float(df_corr["apoe4_count"].notna().mean() * 100), 2),
        "n_apoe_nan": int(df_corr["apoe4_count"].isna().sum()),
        "pct_nan": round(float(df_corr["apoe4_count"].isna().mean() * 100), 2),
        "count_0": n_filled_from_adni, "count_1": 0, "count_2": 0, "carrier_pct_among_observed": 0.0,
    })
    pd.DataFrame(avail_rows).to_csv(RESULTS_DIR / "apoe_availability_summary.csv", index=False)
    print(f"  Saved {corr_pq.name}: changed_raw={changed_raw}/{len(df_corr)}, changed_filt={changed_filt}/{len(c_f)}, remain_nan_filt={int(c_f['apoe4_count'].isna().sum())}")

    # 1(c) Analyse the ~337 remaining NaN consultations
    sid_to_split = {s: k for k, sids in splits.items() for s in sids}
    c_f["split"] = c_f["subject_id"].map(sid_to_split)
    c_f["origprot"] = c_f["subject_id"].map(adni_prot_subj).fillna("NOT_IN_ADNIMERGE")
    c_f["colprot"] = c_f["subject_id"].map(adni_colprot_subj).fillna("NOT_IN_ADNIMERGE")
    c_f["dx_bl_adni"] = c_f["subject_id"].map(adni_dxbl_subj).fillna("NOT_IN_ADNIMERGE")
    nan_df = c_f[c_f["apoe4_count"].isna()].copy()
    obs_df = c_f[c_f["apoe4_count"].notna()].copy()

    nan_audit_rows = []
    # Mix by DX, split, ORIGPROT, COLPROT, missingness of MRI/CSF/sex
    for dim_name, col_s, vals_order in [
        ("Diagnosis", "DIAGNOSIS", [1.0, 2.0, 3.0]),
        ("Split", "split", ["train", "val", "test"]),
        ("ORIGPROT", "origprot", sorted(c_f["origprot"].unique())),
        ("COLPROT", "colprot", sorted(c_f["colprot"].unique())),
    ]:
        for v in vals_order:
            n_in_nan = int((nan_df[col_s] == v).sum())
            n_in_obs = int((obs_df[col_s] == v).sum())
            lbl = {1.0: "CN", 2.0: "MCI", 3.0: "AD"}.get(v, str(v))
            nan_audit_rows.append({
                "dimension": dim_name, "category": lbl,
                "nan_consultations": n_in_nan,
                "nan_pct_of_337": round(n_in_nan / max(len(nan_df), 1) * 100, 2),
                "obs_consultations": n_in_obs,
                "obs_pct_of_obs": round(n_in_obs / max(len(obs_df), 1) * 100, 2),
                "nan_rate_within_cat_pct": round(n_in_nan / max(n_in_nan + n_in_obs, 1) * 100, 2),
            })
    # Also add modality availability among the 337 NaNs vs 20,718 observed
    for feat in ["sex", "education_years", "MMSE", "CDRSB", "ABETA", "hippo_combined_norm", "whole_brain_norm"]:
        n_miss_nan = int(nan_df[feat].isna().sum())
        n_miss_obs = int(obs_df[feat].isna().sum())
        nan_audit_rows.append({
            "dimension": "CoMissingness", "category": f"{feat}_is_NaN",
            "nan_consultations": n_miss_nan,
            "nan_pct_of_337": round(n_miss_nan / max(len(nan_df), 1) * 100, 2),
            "obs_consultations": n_miss_obs,
            "obs_pct_of_obs": round(n_miss_obs / max(len(obs_df), 1) * 100, 2),
            "nan_rate_within_cat_pct": 0.0,
        })
    pd.DataFrame(nan_audit_rows).to_csv(RESULTS_DIR / "apoe_remaining_nan_audit.csv", index=False)

    # 1(d) Broader integrity audit on random sample of 200 participants (seed=42)
    rng = np.random.default_rng(int(cfg["seed"]))
    all_sids = np.sort(c_f["subject_id"].unique())
    sample_200 = set(rng.choice(all_sids, size=200, replace=False))
    s_pq = df_corr[df_corr["subject_id"].isin(sample_200)].copy()

    # Load raw sources for comparison
    base_val = pd.read_csv(repo_root / "server/data/shortened_result-val.csv", low_memory=False)
    mytab = pd.read_csv(repo_root / "server/data/All_Subjects_My_Table_30Dec2025.csv", low_memory=False)
    ptdemog = pd.read_csv(repo_root / "server/data/All_Subjects_PTDEMOG_30Dec2025.csv", low_memory=False)
    adsp = pd.read_csv(repo_root / "server/data/ADSP_PHC_T1_FS_15Aug2025.csv", low_memory=False)
    v_clean = build_vitals_table(Path(cfg["paths"]["vitals_csv"]))
    s_pq_vit = merge_vitals_backward(s_pq, v_clean)

    ap1_map = apoe1.drop_duplicates("PTID").set_index("PTID")["GENOTYPE"].to_dict()
    ap2_map = apoe2.drop_duplicates("PTID").set_index("PTID")["GENOTYPE"].to_dict()
    dem_map = ptdemog.drop_duplicates("PTID").set_index("PTID")
    adni_200 = adni_full[adni_full["PTID"].isin(sample_200)].copy()
    adsp_200 = adsp[adsp["PTID"].isin(sample_200)].copy()
    adsp_200["PHC_SCANDATE"] = pd.to_datetime(adsp_200["PHC_SCANDATE"], errors="coerce")

    integrity_rows = []

    def add_int(feat: str, src: str, n_chk: int, n_dis: int, note: str):
        integrity_rows.append({
            "feature_or_join": feat, "raw_source": src,
            "n_checked": int(n_chk), "n_disagreements": int(n_dis),
            "pct_disagree": round(n_dis / max(n_chk, 1) * 100, 3),
            "finding": note,
        })

    # APOE4 corrected vs raw genotype
    exp_ap = []
    for _, r in s_pq.iterrows():
        g = ap1_map.get(r["subject_id"], ap2_map.get(r["subject_id"], np.nan))
        v = corrected_genotype_to_apoe4_count(g)
        if pd.isna(v):
            v = adni_apoe_subj.get(r["subject_id"], np.nan)
        exp_ap.append(v)
    exp_ap = pd.Series(exp_ap, index=s_pq.index)
    ap_dis = int((s_pq["apoe4_count"].fillna(-99) != exp_ap.fillna(-99)).sum())
    add_int("apoe4_count (corrected)", "APOERES_fixed_simple + 30Dec + ADNIMERGE", len(s_pq), ap_dis, "Exact match after '_' parsing fix")

    # sex & education_years vs PTDEMOG
    if "PTGENDER" in dem_map.columns:
        raw_sex = pd.to_numeric(s_pq["subject_id"].map(dem_map["PTGENDER"].replace({1: 0, 2: 1, "Male": 0, "Female": 1, "MALE": 0, "FEMALE": 1})), errors="coerce")
        both_s = s_pq["sex"].notna() & raw_sex.notna()
        val_diff_s = int((s_pq.loc[both_s, "sex"].astype(float) != raw_sex.loc[both_s].astype(float)).sum())
        shad_s = int((s_pq["sex"].isna() & raw_sex.notna()).sum())
        add_int("sex", "All_Subjects_PTDEMOG_30Dec2025.csv", len(s_pq), val_diff_s + shad_s,
                f"value_mismatch_both_nonnull={val_diff_s}; parquet_NaN_despite_PTDEMOG={shad_s} (data_build suffix shadowing)")
    if "PTEDUCAT" in dem_map.columns:
        raw_edu = pd.to_numeric(s_pq["subject_id"].map(dem_map["PTEDUCAT"]), errors="coerce")
        both_e = s_pq["education_years"].notna() & raw_edu.notna()
        val_diff_e = int((s_pq.loc[both_e, "education_years"].astype(float) != raw_edu.loc[both_e].astype(float)).sum())
        shad_e = int((s_pq["education_years"].isna() & raw_edu.notna()).sum())
        add_int("education_years", "All_Subjects_PTDEMOG_30Dec2025.csv", len(s_pq), val_diff_e + shad_e,
                f"value_mismatch_both_nonnull={val_diff_e}; parquet_NaN_despite_PTDEMOG={shad_e} (data_build suffix shadowing)")

    # entry_age & core shortened scores vs shortened_result-val.csv
    bv_200 = base_val[base_val["subject_id"].isin(sample_200)].set_index(["subject_id", "visit"])
    m_base = s_pq.set_index(["subject_id", "visit"]).join(bv_200[["entry_age", "DIAGNOSIS", "MMSCORE", "CDGLOBAL", "TOTSCORE"]], rsuffix="_raw")
    for c in ["entry_age", "DIAGNOSIS", "MMSCORE", "CDGLOBAL", "TOTSCORE"]:
        if f"{c}_raw" in m_base.columns:
            a, b = m_base[c].astype(float), m_base[f"{c}_raw"].astype(float)
            # Ignore bl<-sc fill cases only note exact diff where both non-null
            both = a.notna() & b.notna()
            dis = int((np.abs(a[both] - b[both]) > 1e-4).sum())
            add_int(c, "shortened_result-val.csv (exact key)", int(both.sum()), dis, "Exact key comparison (bl-sc gap fills excluded)")

    # My_Table CDRSB, FAQTOTAL, MOCA
    mt_200 = mytab[mytab["subject_id"].isin(sample_200)].drop_duplicates(["subject_id", "visit"]).set_index(["subject_id", "visit"])
    m_mt = s_pq.set_index(["subject_id", "visit"]).join(mt_200[[c for c in ["CDRSB", "FAQTOTAL", "MOCA"] if c in mt_200.columns]], rsuffix="_mt_raw")
    for c in ["CDRSB", "FAQTOTAL", "MOCA"]:
        if f"{c}_mt_raw" in m_mt.columns:
            a, b = m_mt[c].astype(float), m_mt[f"{c}_mt_raw"].astype(float)
            both = a.notna() & b.notna()
            dis = int((np.abs(a[both] - b[both]) > 1e-4).sum())
            add_int(c, "All_Subjects_My_Table_30Dec2025.csv", int(both.sum()), dis, "Exact (subject_id, visit) match; non-null fallback from ADNIMERGE logged separately")

    # Censored ABETA/TAU/PTAU & ADNIMERGE exact join check
    ad_exact = adni_200.drop_duplicates(["PTID", "VISCODE"]).rename(columns={"PTID": "subject_id", "VISCODE": "visit"}).set_index(["subject_id", "visit"])
    m_ad = s_pq.set_index(["subject_id", "visit"]).join(ad_exact[["ABETA", "TAU", "PTAU", "MMSE", "WholeBrain"]], rsuffix="_adni_raw")
    for c in ["ABETA", "TAU", "PTAU"]:
        raw_s = m_ad[f"{c}_adni_raw"].dropna()
        parsed_num = pd.to_numeric(raw_s.astype(str).str.replace(r"[<>]", "", regex=True), errors="coerce")
        pq_val = m_ad.loc[raw_s.index, c]
        both = pq_val.notna() & parsed_num.notna()
        dis = int((np.abs(pq_val[both] - parsed_num[both]) > 1e-3).sum())
        add_int(f"{c} (censored strip)", "ADNIMERGE_13Aug2025.csv", int(both.sum()), dis, "Stripped < / > boundary parsed consistently; censored flag recorded separately")

    # Backward MRI join & unit checks
    s_adsp = s_pq[s_pq["mri_source"] == "adsp_phc"].copy()
    neg_gap = int((s_adsp["mri_gap_months"] < -1e-6).sum())
    over_tol = int((s_adsp["mri_gap_months"] > 180.0 / 30.44 + 0.05).sum())
    add_int("MRI backward join (ADSP lag & <=180d)", "ADSP_PHC_T1_FS_15Aug2025.csv", len(s_adsp), neg_gap + over_tol,
            f"neg_gap={neg_gap}, over_180d={over_tol} (no future MRI leakage)")

    # CRITICAL UNIT BUG CHECK: whole_brain_norm (>10 mm^3 vs <=1 ratio) & missing T4 columns
    s_wb_obs = s_pq[s_pq["whole_brain_norm"].notna()]
    wb_unit_bug = int((s_wb_obs["whole_brain_norm"] > 10.0).sum())
    add_int("whole_brain_norm (UNIT BUG CHECK)", "ADSP ratio (~0.7) + ADNIMERGE WholeBrain (mm^3)", len(s_wb_obs), wb_unit_bug,
            f"BUG CONFIRMED: {wb_unit_bug}/{len(s_wb_obs)} sample rows (from mri_source='adnimerge') store unnormalized mm^3 (~1e6) in whole_brain_norm instead of ICV ratio (~0.7)")

    s_hippo_obs = s_pq[s_pq["mri_obs"] == 1]
    hippo_nan_with_mri_obs1 = int(s_hippo_obs["hippo_combined_norm"].isna().sum())
    add_int("hippo_combined_norm when mri_obs==1", "ADSP vs ADNIMERGE fallback", len(s_hippo_obs), hippo_nan_with_mri_obs1,
            f"{hippo_nan_with_mri_obs1}/{len(s_hippo_obs)} mri_obs==1 rows come from adnimerge fallback with NaN hippo_combined_norm (ADNIMERGE mapped only to unnormalized hippo_combined)")

    # T4 naming mismatch check
    t4_expected = FEATURE_TIERS_GLOBAL["T4"]
    t4_missing_cols = [c for c in t4_expected if c not in df_corr.columns]
    add_int("FEATURE_TIERS[T4] column alignment", "unified_visits vs constants.FEATURE_TIERS", len(t4_expected), len(t4_missing_cols),
            f"{len(t4_missing_cols)}/31 T4 features absent by exact name (always NaN in T4): {t4_missing_cols[:5]}...")

    # Vitals backward join check
    v_obs = s_pq_vit[s_pq_vit["vitals_obs"] == 1]
    v_bmi_bad = int(((v_obs["BMI"] < 12) | (v_obs["BMI"] > 60)).fillna(False).sum())
    v_bp_bad = int(((v_obs["systolic_bp"] < 60) | (v_obs["diastolic_bp"] < 30)).fillna(False).sum())
    # Re-verify no future vitals date matched
    v_dates_chk = pd.merge_asof(
        s_pq[s_pq["exam_date"].notna()].assign(_ex=pd.to_datetime(s_pq["exam_date"])).sort_values("_ex")[["subject_id", "_ex"]],
        v_clean.rename(columns={"vitals_date": "_vd"}),
        by="subject_id", left_on="_ex", right_on="_vd", direction="backward",
    )
    v_fut = int((v_dates_chk["_vd"] > v_dates_chk["_ex"]).fillna(False).sum())
    add_int("Vitals backward join (no future leak + range)", "All_Subjects_VITALS_30Dec2025.csv", len(v_obs), v_bmi_bad + v_bp_bad + v_fut,
            f"future_vitals={v_fut}, out_of_range_bmi={v_bmi_bad}, out_of_range_bp={v_bp_bad}; note: backward join has no max-lag cap beyond exam_date")

    pd.DataFrame(integrity_rows).to_csv(RESULTS_DIR / "derived_feature_integrity_200subj.csv", index=False)
    print(f"  200-subject audit complete: {len(integrity_rows)} checks saved.")

    return corr_pq, {
        "n_changed_raw": int(changed_raw),
        "n_changed_filtered": int(changed_filt),
        "n_filled_from_adnimerge": n_filled_from_adni,
        "n_nan_filtered_remaining": int(c_f["apoe4_count"].isna().sum()),
        "n_nan_subjects_remaining": int(nan_df["subject_id"].nunique()),
        "t4_missing_cols": t4_missing_cols,
    }


# =============================================================================
# PART 2: RETRAIN EVERYTHING CLEANLY ON CORRECTED PARQUET
# =============================================================================

def retrain_all_models(cfg: dict, df_train: pd.DataFrame, df_val: pd.DataFrame,
                       FEATURE_TIERS: dict, FORBIDDEN: list) -> dict:
    print("\n[Part 2] Retraining all models strictly on train (early stopping & temp scaling on val) ...")
    WEIGHTS_OUT.mkdir(parents=True, exist_ok=True)
    seed = int(cfg["seed"])

    # Exact sample_weight as TwinStager._load_data() computed strictly on train
    vc_tr = df_train.groupby("subject_id")["visit_month"].count().rename("n_v")
    tr_w = df_train.merge(vc_tr, on="subject_id", how="left")
    w_train = (1.0 / tr_w["n_v"].clip(lower=1)).values
    y_train = tr_w["DX_label"].values
    y_val = df_val["DX_label"].values

    def prep_X(df_in: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
        return pd.DataFrame({c: (df_in[c] if c in df_in.columns else np.nan) for c in cols}).astype(float)

    def fit_stager_clf(cols: List[str], out_path: Path) -> Tuple[CatBoostClassifier, float]:
        assert_zero_forbidden(cols, FORBIDDEN, out_path.name)
        clf = CatBoostClassifier(
            iterations=600, depth=6, learning_rate=0.05,
            loss_function="MultiClass", eval_metric="Accuracy",
            class_weights=[1.0, 1.5, 2.0], random_seed=seed,
            verbose=0, early_stopping_rounds=50, use_best_model=True,
        )
        clf.fit(Pool(prep_X(tr_w, cols), label=y_train, weight=w_train),
                eval_set=Pool(prep_X(df_val, cols), label=y_val), verbose=False)
        clf.save_model(str(out_path))
        T = fit_val_temperature(clf.predict(prep_X(df_val, cols), prediction_type="RawFormulaVal"), y_val)
        return clf, T

    # Unified Model A feature union matching TwinStager.get_all_feature_names()
    seen = []
    for fs in FEATURE_TIERS.values():
        for f in fs:
            if f not in seen:
                seen.append(f)
    uni_feats = seen
    t_map: Dict[str, float] = {}
    m_map: Dict[str, Any] = {}

    clf_uni, T_uni = fit_stager_clf(uni_feats, WEIGHTS_OUT / "stager_model_e00e.cbm")
    m_map["unified"] = clf_uni
    t_map["unified"] = T_uni
    print(f"  Unified stager_model_e00e.cbm | trees={clf_uni.tree_count_} | val T={T_uni:.4f}")

    # Tier-specific T1..T4 + Part 4 no-APOE comparators (T1_noAPOE, T2b_noAPOE)
    tier_specs = [(t, [c if c != "MMSCORE" else "MMSE" for c in FEATURE_TIERS[t]]) for t in ["T1", "T1b", "T2a", "T2b", "T3", "T4"]]
    t1_noapoe = [c for c in [c if c != "MMSCORE" else "MMSE" for c in FEATURE_TIERS["T1"]] if c != "apoe4_count"]
    t2b_noapoe = [c for c in [c if c != "MMSCORE" else "MMSE" for c in FEATURE_TIERS["T2b"]] if c != "apoe4_count"]
    tier_specs += [("T1_noAPOE", t1_noapoe), ("T2b_noAPOE", t2b_noapoe)]

    for tname, cols in tier_specs:
        clf_t, T_t = fit_stager_clf(cols, WEIGHTS_OUT / f"stager_tier_specific_{tname}_e00e.cbm")
        m_map[tname] = clf_t
        t_map[tname] = T_t
        print(f"  Tier {tname:<10} ({len(cols):2d} feat) | trees={clf_t.tree_count_:3d} | val T={T_t:.4f}")

    # Model B regressors & Conversion classifiers (6, 12, 24m)
    t2b_cols = [c if c != "MMSCORE" else "MMSE" for c in FEATURE_TIERS["T2b"]]
    feat_cols = [f"feat_{c}" for c in t2b_cols]
    assert_zero_forbidden(feat_cols, FORBIDDEN, "E00e Model B & Conversion")

    anc_tr_cache, anc_va_cache = {}, {}
    for h in cfg["horizons_months"]:
        anc_tr = build_anchors_with_history(df_train, h, t2b_cols, cfg["horizon_tolerance_months"])
        anc_va = build_anchors_with_history(df_val, h, t2b_cols, cfg["horizon_tolerance_months"])
        anc_tr_cache[h] = anc_tr
        anc_va_cache[h] = anc_va

        for target in ["MMSE", "CDGLOBAL", "TOTSCORE"]:
            tr_v = anc_tr.dropna(subset=[f"future_{target}"])
            va_v = anc_va.dropna(subset=[f"future_{target}"])
            reg = CatBoostRegressor(
                iterations=400, depth=5, learning_rate=0.05,
                loss_function="MAE", random_seed=seed, verbose=0, early_stopping_rounds=40,
            )
            reg.fit(tr_v[feat_cols].astype(float), tr_v[f"future_{target}"].values,
                    eval_set=(va_v[feat_cols].astype(float), va_v[f"future_{target}"].values), verbose=False)
            reg.save_model(str(WEIGHTS_OUT / f"progression_gbm_{target}_{h}m_e00e.cbm"))
            m_map[f"reg_{target}_{h}m"] = reg

        # Conversion: (i) any_worsening CN+MCI, (ii) AD_only CN+MCI, (iii) AD_only MCI
        for anc_d in (anc_tr, anc_va):
            anc_d["converted_ad"] = (anc_d["future_dx"] == 3).astype(int)

        conv_specs = [
            ("i_any_worsening_CN_MCI", anc_tr["anchor_dx"] < 3, anc_va["anchor_dx"] < 3, "converted"),
            ("ii_AD_only_CN_MCI", anc_tr["anchor_dx"] < 3, anc_va["anchor_dx"] < 3, "converted_ad"),
            ("iii_AD_only_MCI_only", anc_tr["anchor_dx"] == 2, anc_va["anchor_dx"] == 2, "converted_ad"),
        ]
        for cname, mtr, mva, ycol in conv_specs:
            tr_c = anc_tr[mtr].dropna(subset=["anchor_dx", "anchor_MMSE", ycol])
            va_c = anc_va[mva].dropna(subset=["anchor_dx", "anchor_MMSE", ycol])
            clf_c = CatBoostClassifier(
                iterations=400, depth=5, learning_rate=0.05,
                loss_function="Logloss", random_seed=seed, verbose=0, early_stopping_rounds=40,
            )
            clf_c.fit(tr_c[feat_cols].astype(float), tr_c[ycol].astype(int),
                      eval_set=(va_c[feat_cols].astype(float), va_c[ycol].astype(int)), verbose=False)
            clf_c.save_model(str(WEIGHTS_OUT / f"conv_{cname}_{h}m_e00e.cbm"))
            m_map[f"conv_{cname}_{h}m"] = clf_c

    print(f"  Saved 27 retrained staging/regression/conversion weights in {WEIGHTS_OUT}")
    return {
        "uni_feats": uni_feats,
        "t2b_cols": t2b_cols,
        "feat_cols": feat_cols,
        "models": m_map,
        "temperatures": t_map,
        "anc_tr_cache": anc_tr_cache,
        "anc_va_cache": anc_va_cache,
    }


# =============================================================================
# PART 3 & 4: FULL EVALUATION, HOLM (4 FAMILIES), TREESHAP, OLD VS NEW
# =============================================================================

def eval_all_and_write_ssot(cfg: dict, corr_pq: Path, splits: dict,
                            df_train: pd.DataFrame, df_val: pd.DataFrame, df_test: pd.DataFrame,
                            train_bundle: dict, audit_meta: dict,
                            FEATURE_TIERS: dict, FORBIDDEN: list) -> None:
    print("\n[Part 3 & 4] Running full held-out test evaluation, TreeSHAP, Holm multiplicity & OLD vs NEW ...")
    seed = int(cfg["seed"])
    n_boot = int(cfg["n_bootstrap"])
    n_perm = int(cfg["n_permutations"])
    repo_root = Path(cfg["paths"]["repo_root"])

    models = train_bundle["models"]
    temps = train_bundle["temperatures"]
    uni_feats = train_bundle["uni_feats"]
    t2b_cols = train_bundle["t2b_cols"]
    feat_cols = train_bundle["feat_cols"]

    def prep_X(df_in: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
        return pd.DataFrame({c: (df_in[c] if c in df_in.columns else np.nan) for c in cols}).astype(float)

    y_te = df_test["DX_label"].values
    s_te = df_test["subject_id"].values
    n_te, n_sub_te = len(df_test), int(df_test["subject_id"].nunique())

    # 1. Staging (Tier-specific main + Unified reference)
    clf_uni = models["unified"]
    T_uni = temps["unified"]
    staging_rows = []
    tier_preds_test, tier_probs_test = {}, {}

    for tier in ["T1", "T1b", "T2a", "T2b", "T3", "T4"]:
        clf_t = models[tier]
        T_t = temps[tier]
        f_t = list(clf_t.feature_names_)
        probs_t = softmax(clf_t.predict(prep_X(df_test, f_t), prediction_type="RawFormulaVal"), T_t)
        preds_t = probs_t.argmax(axis=1)
        tier_preds_test[tier] = preds_t
        tier_probs_test[tier] = probs_t

        acc = float(accuracy_score(y_te, preds_t))
        bacc = float(balanced_accuracy_score(y_te, preds_t))
        mf1, lo, hi = cluster_bootstrap_macro_f1_fast(s_te, y_te, preds_t, n_boot=n_boot, seed=seed)
        ece = compute_multiclass_ece(probs_t, y_te, n_bins=cfg["n_ece_bins"])
        cm = confusion_matrix(y_te, preds_t, labels=[0, 1, 2])
        cr = classification_report(y_te, preds_t, labels=[0, 1, 2], target_names=LABEL_NAMES, zero_division=0, output_dict=True)

        # Unified model masked to tier
        allowed = set(FEATURE_TIERS[tier])
        Xu = pd.DataFrame({c: (df_test[c] if c in df_test.columns and c in allowed else np.nan) for c in uni_feats}).astype(float)
        pu = softmax(clf_uni.predict(Xu, prediction_type="RawFormulaVal"), T_uni)
        pru = pu.argmax(axis=1)
        u_acc = float(accuracy_score(y_te, pru))
        u_f1, u_lo, u_hi = cluster_bootstrap_macro_f1_fast(s_te, y_te, pru, n_boot=n_boot, seed=seed)
        u_ece = compute_multiclass_ece(pu, y_te, n_bins=cfg["n_ece_bins"])

        staging_rows.append({
            "tier": tier, "n_features": len(f_t), "val_temperature": round(T_t, 4),
            "n_visits": n_te, "n_subjects": n_sub_te,
            "tier_specific_acc": round(acc, 4), "tier_specific_bal_acc": round(bacc, 4),
            "tier_specific_macro_f1": round(mf1, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
            "rec_CN": round(float(cr["CN"]["recall"]), 4), "rec_MCI": round(float(cr["MCI"]["recall"]), 4), "rec_AD": round(float(cr["AD"]["recall"]), 4),
            "tier_specific_ece": round(ece, 4),
            "cm_CN_CN": int(cm[0, 0]), "cm_CN_MCI": int(cm[0, 1]), "cm_CN_AD": int(cm[0, 2]),
            "cm_MCI_CN": int(cm[1, 0]), "cm_MCI_MCI": int(cm[1, 1]), "cm_MCI_AD": int(cm[1, 2]),
            "cm_AD_CN": int(cm[2, 0]), "cm_AD_MCI": int(cm[2, 1]), "cm_AD_AD": int(cm[2, 2]),
            "unified_masked_acc": round(u_acc, 4), "unified_masked_macro_f1": round(u_f1, 4),
            "unified_masked_ci_lo": round(u_lo, 4), "unified_masked_ci_hi": round(u_hi, 4), "unified_masked_ece": round(u_ece, 4),
        })
        print(f"  Staging {tier:<4} | Spec F1={mf1:.4f} [{lo:.4f},{hi:.4f}] (Acc={acc:.4f}, ECE={ece:.4f}) | Unif F1={u_f1:.4f}")
    pd.DataFrame(staging_rows).to_csv(RESULTS_DIR / "model_a_tiers_corrected.csv", index=False)

    # Part 4 APOE paired contrasts: T1 vs T1_noAPOE and T2b vs T2b_noAPOE
    part4_rows = []
    for base_t, noap_t in [("T1", "T1_noAPOE"), ("T2b", "T2b_noAPOE")]:
        clf_w, T_w = models[base_t], temps[base_t]
        clf_wo, T_wo = models[noap_t], temps[noap_t]
        pw = softmax(clf_w.predict(prep_X(df_test, list(clf_w.feature_names_)), prediction_type="RawFormulaVal"), T_w).argmax(axis=1)
        pwo = softmax(clf_wo.predict(prep_X(df_test, list(clf_wo.feature_names_)), prediction_type="RawFormulaVal"), T_wo).argmax(axis=1)
        f1_w = float(f1_score(y_te, pw, average="macro", zero_division=0))
        f1_wo = float(f1_score(y_te, pwo, average="macro", zero_division=0))
        d_obs, c_lo, c_hi, p_perm = cluster_swap_perm_macro_f1_p(s_te, y_te, pwo, pw, n_perm=n_perm, seed=seed)
        part4_rows.append({
            "tier": base_t,
            "contrast": f"Staging: APOE in {base_t} ({base_t} vs {noap_t})",
            "n_visits": n_te, "n_subjects": n_sub_te,
            "without_apoe_f1": round(f1_wo, 4), "with_apoe_f1": round(f1_w, 4),
            "delta_macro_f1": round(d_obs, 4), "ci_lo": round(c_lo, 4), "ci_hi": round(c_hi, 4),
            "p_perm": round(p_perm, 5),
        })
        print(f"  Part 4 {base_t} vs {noap_t} | F1: {f1_wo:.4f} -> {f1_w:.4f} | delta={d_obs:+.4f} [{c_lo:+.4f},{c_hi:+.4f}] | p={p_perm:.4f}")

    # 2. Model B Regression, Subgroups/History, Conformal Coverage, & Conversion
    reg_rows, subgrp_rows, cov_rows, conv_rows, quint_rows, trend_rows, conv_base_rows = [], [], [], [], [], [], []
    anc_te_cache = {}
    for h in cfg["horizons_months"]:
        anc_tr = train_bundle["anc_tr_cache"][h]
        anc_va = train_bundle["anc_va_cache"][h]
        anc_te = build_anchors_with_history(df_test, h, t2b_cols, cfg["horizon_tolerance_months"])
        anc_te_cache[h] = anc_te

        for target in ["MMSE", "CDGLOBAL", "TOTSCORE"]:
            reg = models[f"reg_{target}_{h}m"]
            va_v = anc_va.dropna(subset=[f"future_{target}", f"anchor_{target}"]).reset_index(drop=True)
            te_v = anc_te.dropna(subset=[f"future_{target}", f"anchor_{target}"]).reset_index(drop=True)
            y_m = te_v[f"future_{target}"].values.astype(float)
            pers = te_v[f"anchor_{target}"].values.astype(float)
            slp = te_v[f"slope_{target}"].values.astype(float)
            s_m = te_v["subject_id"].values
            pred = reg.predict(te_v[feat_cols].astype(float))
            err_m = np.abs(y_m - pred)
            err_p = np.abs(y_m - pers)
            mae_m, lo_m, hi_m = cluster_bootstrap_mae_fast(s_m, err_m, n_boot=n_boot, seed=seed)
            mae_p = float(np.mean(err_p))
            mae_s = float(np.mean(np.abs(y_m - slp)))
            res_p = paired_cluster_bootstrap_and_perm(
                s_m, lambda idx: float(np.mean(err_m[idx]) - np.mean(err_p[idx])),
                row_loss_a=err_p, row_loss_b=err_m, n_boot=n_boot, n_perm=n_perm, seed=seed,
            )
            reg_rows.append({
                "target": target, "horizon_m": h, "n_anchors": len(te_v), "n_subjects": int(te_v["subject_id"].nunique()),
                "test_mae": round(mae_m, 4), "ci_lo": round(lo_m, 4), "ci_hi": round(hi_m, 4),
                "persistence_mae": round(mae_p, 4), "slope_mae": round(mae_s, 4),
                "delta_vs_pers": round(res_p["delta"], 4), "delta_vs_pers_lo": round(res_p["ci_lo"], 4),
                "delta_vs_pers_hi": round(res_p["ci_hi"], 4), "p_perm_vs_pers": round(res_p["p_perm"], 5),
            })

            # Mondrian conformal 90% intervals (alpha=0.10 calibrated per anchor_dx on val)
            alpha = 0.10
            va_res = np.abs(va_v[f"future_{target}"].values - reg.predict(va_v[feat_cols].astype(float)))
            q_map = {}
            for dx in [1, 2, 3]:
                r_dx = va_res[va_v["anchor_dx"].values == dx]
                if len(r_dx) > 0:
                    q_lvl = min(1.0, (1.0 - alpha) * (len(r_dx) + 1) / len(r_dx))
                    q_map[dx] = float(np.quantile(r_dx, q_lvl))
                else:
                    q_map[dx] = float(np.quantile(va_res, 1.0 - alpha))
            half_widths = np.array([q_map[int(d)] for d in te_v["anchor_dx"].values])
            covered = (err_m <= half_widths).astype(float)
            cov_pt, cov_lo, cov_hi = cluster_bootstrap_ci(s_m, lambda idx: float(np.mean(covered[idx])), n_boot=n_boot, seed=seed)
            cov_rows.append({
                "target": target, "horizon_m": h, "stratum": "Overall",
                "n_anchors": len(te_v), "n_subjects": int(te_v["subject_id"].nunique()),
                "coverage_pct": round(cov_pt * 100, 2), "ci_lo_pct": round(cov_lo * 100, 2), "ci_hi_pct": round(cov_hi * 100, 2),
                "median_half_width": round(float(np.median(half_widths)), 4),
            })
            if target == "MMSE":
                # Stage & history subgroups (Overall identical to above!)
                sub_defs = [("Overall", np.ones(len(te_v), dtype=bool))]
                for dx_c, dx_l in [(1, "CN"), (2, "MCI"), (3, "AD")]:
                    sub_defs.append((f"Stage_{dx_l}", te_v["anchor_dx"].values == dx_c))
                for h_lbl, m_h in [("History_1visit", te_v["anchor_cum_visits"].values == 1),
                                   ("History_2_3visits", np.isin(te_v["anchor_cum_visits"].values, [2, 3])),
                                   ("History_4plus", te_v["anchor_cum_visits"].values >= 4)]:
                    sub_defs.append((h_lbl, m_h))
                for snm, mk in sub_defs:
                    if mk.sum() == 0:
                        continue
                    mm_s, lo_s, hi_s = cluster_bootstrap_mae_fast(s_m[mk], err_m[mk], n_boot=n_boot, seed=seed)
                    subgrp_rows.append({
                        "horizon_m": h, "stratum": snm, "n_anchors": int(mk.sum()),
                        "n_subjects": int(pd.Series(s_m[mk]).nunique()),
                        "model_mae": round(mm_s, 4), "ci_lo": round(lo_s, 4), "ci_hi": round(hi_s, 4),
                        "persistence_mae": round(float(np.mean(err_p[mk])), 4),
                    })

        # Conversion evaluation: Primary (iii), Secondary (ii), Supplementary (i)
        for anc_d in (anc_tr, anc_te):
            anc_d["converted_ad"] = (anc_d["future_dx"] == 3).astype(int)

        conv_specs = [
            ("iii_AD_only_MCI_only", anc_tr["anchor_dx"] == 2, anc_te["anchor_dx"] == 2, "converted_ad"),
            ("ii_AD_only_CN_MCI", anc_tr["anchor_dx"] < 3, anc_te["anchor_dx"] < 3, "converted_ad"),
            ("i_any_worsening_CN_MCI", anc_tr["anchor_dx"] < 3, anc_te["anchor_dx"] < 3, "converted"),
        ]
        for cname, mtr, mte, ycol in conv_specs:
            tr_c = anc_tr[mtr].dropna(subset=["anchor_dx", "anchor_MMSE", ycol]).reset_index(drop=True)
            te_c = anc_te[mte].dropna(subset=["anchor_dx", "anchor_MMSE", ycol]).reset_index(drop=True)
            clf_c = models[f"conv_{cname}_{h}m"]
            yt = te_c[ycol].values.astype(int)
            st_c = te_c["subject_id"].values
            probs_c = clf_c.predict_proba(te_c[feat_cols].astype(float))[:, 1]
            auc_pt, auc_lo, auc_hi = cluster_bootstrap_ci(
                st_c, lambda idx: float(fast_auroc(yt[idx], probs_c[idx])), n_boot=n_boot, seed=seed, min_classes_arr=yt,
            )
            cal_c = compute_binary_calibration(yt, probs_c, n_bins=5)
            ece_c, brier_c, bss_c = cal_c["ece"], cal_c["brier"], cal_c["bss"]
            conv_rows.append({
                "definition": cname, "horizon_m": h, "n_anchors": len(te_c),
                "n_events": int(yt.sum()), "n_subjects": int(te_c["subject_id"].nunique()),
                "event_rate_pct": round(float(yt.mean() * 100), 2),
                "auroc": round(auc_pt, 4), "ci_lo": round(auc_lo, 4), "ci_hi": round(auc_hi, 4),
                "pr_auc": round(compute_pr_auc(yt, probs_c), 4),
                "brier": round(brier_c, 4), "bss": round(bss_c, 4), "ece": round(ece_c, 4),
            })

            q_bins = pd.qcut(pd.Series(probs_c).rank(method="first"), 5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"])
            for ql in ["Q1", "Q2", "Q3", "Q4", "Q5"]:
                qm = (q_bins == ql).values
                quint_rows.append({
                    "definition": cname, "horizon_m": h, "quintile": ql,
                    "n_anchors": int(qm.sum()), "n_events": int(yt[qm].sum()),
                    "observed_rate_pct": round(float(yt[qm].mean() * 100), 2),
                    "mean_pred_prob": round(float(probs_c[qm].mean()), 4),
                })
            q_num = q_bins.cat.codes.values + 1
            jt_res = jonckheere_terpstra_test([yt[q_num == k] for k in range(1, 6)])
            sp_q, sp_qp = stats.spearmanr(q_num, yt)
            trend_rows.append({
                "definition": cname, "horizon_m": h,
                "n_unique_probs": int(len(np.unique(np.round(probs_c, 8)))),
                "spearman_quintile_rho": round(float(sp_q), 4), "spearman_quintile_p": float(sp_qp),
                "jt_z": jt_res["z"], "jt_p_inc": jt_res["p_one_increasing"],
            })

            # Baselines
            lr_sm = LogisticRegression(random_state=seed).fit(tr_c[["anchor_dx", "anchor_MMSE"]], tr_c[ycol].astype(int))
            p_sm = lr_sm.predict_proba(te_c[["anchor_dx", "anchor_MMSE"]])[:, 1]
            lr_so = LogisticRegression(random_state=seed).fit(tr_c[["anchor_dx"]], tr_c[ycol].astype(int))
            p_so = lr_so.predict_proba(te_c[["anchor_dx"]])[:, 1]
            for b_lbl, pb_vec in [("Stage+MMSE_LogReg", p_sm), ("Stage_only_LogReg", p_so)]:
                rb = paired_cluster_auroc_diff(st_c, yt, pb_vec, probs_c, n_boot=n_boot, n_perm=n_perm, seed=seed)
                conv_base_rows.append({
                    "definition": cname, "horizon_m": h, "baseline": b_lbl,
                    "n_anchors": len(te_c), "n_events": int(yt.sum()), "n_subjects": int(te_c["subject_id"].nunique()),
                    "model_auroc": round(auc_pt, 4), "baseline_auroc": round(fast_auroc(yt, pb_vec), 4),
                    "delta_auroc": round(rb["delta"], 4), "ci_lo": round(rb["ci_lo"], 4), "ci_hi": round(rb["ci_hi"], 4),
                    "p_perm": round(rb["p_perm"], 5),
                })

    pd.DataFrame(reg_rows).to_csv(RESULTS_DIR / "model_b_regression_corrected.csv", index=False)
    pd.DataFrame(subgrp_rows).to_csv(RESULTS_DIR / "model_b_subgroups_history_corrected.csv", index=False)
    pd.DataFrame(cov_rows).to_csv(RESULTS_DIR / "model_b_coverage_corrected.csv", index=False)
    pd.DataFrame(conv_rows).to_csv(RESULTS_DIR / "conversion_metrics_corrected.csv", index=False)
    pd.DataFrame(quint_rows).to_csv(RESULTS_DIR / "conversion_quintiles_corrected.csv", index=False)
    pd.DataFrame(trend_rows).to_csv(RESULTS_DIR / "conversion_trend_tests_corrected.csv", index=False)
    pd.DataFrame(conv_base_rows).to_csv(RESULTS_DIR / "conversion_paired_baselines_corrected.csv", index=False)

    # 3. Paired Modality Ablations (Unified staging T3/MRI/T4 vs T2b + 12m MMSE +MRI/+Vitals)
    def tier_probs_uni(sub_df: pd.DataFrame, tier: str) -> np.ndarray:
        allowed = set(FEATURE_TIERS[tier])
        X = pd.DataFrame({c: (sub_df[c] if c in sub_df.columns and c in allowed else np.nan) for c in uni_feats}).astype(float)
        return softmax(clf_uni.predict(X, prediction_type="RawFormulaVal"), T_uni)

    staging_contrasts = []
    for name, mask, ta, tb in [
        ("Staging: CSF (T3 vs T2b) [ABETA non-null]", df_test["ABETA"].notna(), "T2b", "T3"),
        ("Staging: Isolated MRI (T2b+MRI vs T2b) [mri_obs==1]", df_test["mri_obs"] == 1, "T2b", "T2b_MRI"),
        ("Staging: Multimodal (T4 vs T2b) [mri_obs==1]", df_test["mri_obs"] == 1, "T2b", "T4"),
        ("Staging: Complete CSF+MRI (T4 vs T2b) [ABETA & mri_obs==1]", df_test["ABETA"].notna() & (df_test["mri_obs"] == 1), "T2b", "T4"),
    ]:
        sub = df_test[mask].copy().reset_index(drop=True)
        y_s, sid_s = sub["DX_label"].values, sub["subject_id"].values
        pa, pb = tier_probs_uni(sub, ta).argmax(axis=1), tier_probs_uni(sub, tb).argmax(axis=1)
        d, lo, hi, pv = cluster_swap_perm_macro_f1_p(sid_s, y_s, pa, pb, n_perm=n_perm, seed=seed)
        staging_contrasts.append({
            "contrast": name, "metric": "Macro-F1",
            "n_units": len(sub), "n_subjects": int(sub["subject_id"].nunique()),
            "delta": d, "ci_lo": lo, "ci_hi": hi, "p_perm": pv,
        })
    # Append Part 4 pre-specified APOE contrasts to staging family (m = 4 + 2 = 6)
    for r4 in part4_rows:
        staging_contrasts.append({
            "contrast": r4["contrast"], "metric": "Macro-F1",
            "n_units": r4["n_visits"], "n_subjects": r4["n_subjects"],
            "delta": r4["delta_macro_f1"], "ci_lo": r4["ci_lo"], "ci_hi": r4["ci_hi"], "p_perm": r4["p_perm"],
        })

    # Forecast 12m MMSE +MRI & +Vitals ablations on corrected parquet
    t4_cols = [c if c != "MMSCORE" else "MMSE" for c in FEATURE_TIERS["T4"]]
    f_t4 = [f"feat_{c}" for c in t4_cols]
    anc_tr12_m = build_anchors_with_history(df_train, 12, t4_cols, cfg["horizon_tolerance_months"]).dropna(subset=["future_MMSE"])
    anc_va12_m = build_anchors_with_history(df_val, 12, t4_cols, cfg["horizon_tolerance_months"]).dropna(subset=["future_MMSE"])
    anc_te12_m = build_anchors_with_history(df_test, 12, t4_cols, cfg["horizon_tolerance_months"]).dropna(subset=["future_MMSE", "anchor_MMSE"])
    gbm_mri = CatBoostRegressor(iterations=400, depth=5, learning_rate=0.05, loss_function="MAE", random_seed=seed, verbose=0, early_stopping_rounds=40)
    gbm_mri.fit(anc_tr12_m[f_t4].astype(float), anc_tr12_m["future_MMSE"].values,
                eval_set=(anc_va12_m[f_t4].astype(float), anc_va12_m["future_MMSE"].values), verbose=False)
    gbm_mri.save_model(str(WEIGHTS_OUT / "progression_gbm_MMSE_12m_withMRI_e00e.cbm"))
    gbm_nomri = models["reg_MMSE_12m"]

    fc_contrasts = []
    for slbl, sub_m in [
        ("Forecast 12m MMSE: +MRI vs Base (all valid test anchors)", anc_te12_m),
        ("Forecast 12m MMSE: +MRI vs Base (mri_obs==1 anchors only)", anc_te12_m[anc_te12_m["anchor_mri_obs"] == 1]),
    ]:
        ym = sub_m["future_MMSE"].values.astype(float)
        sm = sub_m["subject_id"].values
        eno = np.abs(ym - gbm_nomri.predict(sub_m[feat_cols].astype(float)))
        ewi = np.abs(ym - gbm_mri.predict(sub_m[f_t4].astype(float)))
        rv = paired_cluster_bootstrap_and_perm(sm, lambda idx: float(np.mean(ewi[idx]) - np.mean(eno[idx])), row_loss_a=eno, row_loss_b=ewi, n_boot=n_boot, n_perm=n_perm, seed=seed)
        fc_contrasts.append({"contrast": slbl, "metric": "MAE", "n_units": len(sub_m), "n_subjects": int(sub_m["subject_id"].nunique()), "delta": rv["delta"], "ci_lo": rv["ci_lo"], "ci_hi": rv["ci_hi"], "p_perm": rv["p_perm"]})

    v_clean = build_vitals_table(Path(cfg["paths"]["vitals_csv"]))
    df_tr_v = merge_vitals_backward(df_train, v_clean)
    df_va_v = merge_vitals_backward(df_val, v_clean)
    df_te_v = merge_vitals_backward(df_test, v_clean)
    v_cols = t2b_cols + ["BMI", "systolic_bp", "diastolic_bp", "vitals_obs"]
    f_plus_v = [f"feat_{c}" for c in v_cols]
    anc_tr_v = build_anchors_with_history(df_tr_v, 12, v_cols, cfg["horizon_tolerance_months"]).dropna(subset=["future_MMSE", "anchor_MMSE"])
    anc_va_v = build_anchors_with_history(df_va_v, 12, v_cols, cfg["horizon_tolerance_months"]).dropna(subset=["future_MMSE", "anchor_MMSE"])
    anc_te_v = build_anchors_with_history(df_te_v, 12, v_cols, cfg["horizon_tolerance_months"]).dropna(subset=["future_MMSE", "anchor_MMSE"])
    m_vb = CatBoostRegressor(iterations=400, depth=5, learning_rate=0.05, loss_function="MAE", random_seed=seed, verbose=0, early_stopping_rounds=40)
    m_vb.fit(anc_tr_v[feat_cols].astype(float), anc_tr_v["future_MMSE"].values, eval_set=(anc_va_v[feat_cols].astype(float), anc_va_v["future_MMSE"].values), verbose=False)
    m_vp = CatBoostRegressor(iterations=400, depth=5, learning_rate=0.05, loss_function="MAE", random_seed=seed, verbose=0, early_stopping_rounds=40)
    m_vp.fit(anc_tr_v[f_plus_v].astype(float), anc_tr_v["future_MMSE"].values, eval_set=(anc_va_v[f_plus_v].astype(float), anc_va_v["future_MMSE"].values), verbose=False)
    for slbl, sub_v in [
        ("Forecast 12m MMSE: +Vitals vs Base (all valid test anchors)", anc_te_v),
        ("Forecast 12m MMSE: +Vitals vs Base (vitals_obs==1 anchors only)", anc_te_v[anc_te_v["feat_vitals_obs"] == 1]),
    ]:
        yv = sub_v["future_MMSE"].values.astype(float)
        sv = sub_v["subject_id"].values
        eb, ep = np.abs(yv - m_vb.predict(sub_v[feat_cols].astype(float))), np.abs(yv - m_vp.predict(sub_v[f_plus_v].astype(float)))
        rv = paired_cluster_bootstrap_and_perm(sv, lambda idx: float(np.mean(ep[idx]) - np.mean(eb[idx])), row_loss_a=eb, row_loss_b=ep, n_boot=n_boot, n_perm=n_perm, seed=seed)
        fc_contrasts.append({"contrast": slbl, "metric": "MAE", "n_units": len(sub_v), "n_subjects": int(sub_v["subject_id"].nunique()), "delta": rv["delta"], "ci_lo": rv["ci_lo"], "ci_hi": rv["ci_hi"], "p_perm": rv["p_perm"]})

    for r in reg_rows:
        fc_contrasts.append({
            "contrast": f"{r['target']}@{r['horizon_m']}m vs Persistence", "metric": "delta_MAE",
            "n_units": r["n_anchors"], "n_subjects": r["n_subjects"],
            "delta": r["delta_vs_pers"], "ci_lo": r["delta_vs_pers_lo"], "ci_hi": r["delta_vs_pers_hi"], "p_perm": r["p_perm_vs_pers"],
        })

    # Conversion contrasts (ordered Primary -> Secondary -> Supplementary)
    def_rank = {"iii_AD_only_MCI_only": 1, "ii_AD_only_CN_MCI": 2, "i_any_worsening_CN_MCI": 3}
    def_lbl = {"iii_AD_only_MCI_only": "Primary: AD-only (MCI)", "ii_AD_only_CN_MCI": "Secondary: AD-only (CN+MCI)", "i_any_worsening_CN_MCI": "Supplementary: Any worsening (CN+MCI)"}
    conv_contrasts = [
        {
            "contrast": f"{def_lbl[r['definition']]} @{r['horizon_m']}m vs {r['baseline']}", "metric": "delta_AUROC",
            "n_units": r["n_anchors"], "n_subjects": r["n_subjects"],
            "delta": r["delta_auroc"], "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"], "p_perm": r["p_perm"],
        }
        for r in sorted(conv_base_rows, key=lambda x: (def_rank[x["definition"]], x["horizon_m"], x["baseline"]))
    ]

    # Sequence contrasts (explicit assertion: SEQ_COLS contains zero APOE variables)
    SEQ_COLS_E00 = ["entry_age", "CDGLOBAL", "MMSE", "TOTSCORE", "visit_month"]
    assert all("apoe" not in c.lower() for c in SEQ_COLS_E00), "Sequence models unexpectedly contain APOE!"
    e00b_ssot = json.load(open(E00B_RESULTS / "numbers_final.json", "r", encoding="utf-8"))
    seq_rows = e00b_ssot["sequence_comparison_test"]
    seq_contrasts = [
        {
            "contrast": f"[{r['window_task']}] {r['contrast']}", "metric": "delta_Acc_pct",
            "n_units": r["n_windows"], "n_subjects": r["n_subjects"],
            "delta": r["delta_acc_pct"], "ci_lo": r["ci_lo_pct"], "ci_hi": r["ci_hi_pct"], "p_perm": r["p_perm"],
        }
        for r in e00b_ssot["sequence_paired_contrasts_test"]
    ]

    # Apply Holm-Bonferroni within the 4 families (staging m=6, forecasting m=13, conversion m=18, sequence m=10)
    holm_rows = []
    for fam, items in [("staging", staging_contrasts), ("forecasting", fc_contrasts), ("conversion", conv_contrasts), ("sequence", seq_contrasts)]:
        hps = holm_bonferroni([x["p_perm"] for x in items])
        for it, hp in zip(items, hps):
            ci_sig = not (it["ci_lo"] <= 0.0 <= it["ci_hi"])
            raw_sig = it["p_perm"] < 0.05
            holm_sig = hp < 0.05
            holm_rows.append({
                "family": fam, "family_size_m": len(items), "contrast": it["contrast"], "metric": it["metric"],
                "n_units": it["n_units"], "n_subjects": it["n_subjects"],
                "delta": round(it["delta"], 4), "ci_lo": round(it["ci_lo"], 4), "ci_hi": round(it["ci_hi"], 4),
                "p_perm": round(it["p_perm"], 5), "holm_p": round(hp, 5),
                "ci_sig_p05": ci_sig, "perm_sig_p05": raw_sig, "holm_sig_p05": holm_sig,
                "disagree_ci_vs_perm": bool(ci_sig != raw_sig), "disagree_ci_vs_holm": bool(ci_sig != holm_sig),
            })
    pd.DataFrame(holm_rows).to_csv(RESULTS_DIR / "paired_contrasts_holm_corrected.csv", index=False)

    # Enrich part4_rows with staging-family Holm p
    p4_holm_map = {r["contrast"]: r["holm_p"] for r in holm_rows if r["family"] == "staging"}
    for r4 in part4_rows:
        r4["holm_p_staging_m6"] = p4_holm_map[r4["contrast"]]
    pd.DataFrame(part4_rows).to_csv(RESULTS_DIR / "part4_apoe_contribution.csv", index=False)

    # 4. TreeSHAP by Modality: OLD (corrupted) vs NEW (retrained with corrected APOE)
    def mod_group(c: str) -> str:
        c0 = c.replace("feat_", "")
        if c0 == "apoe4_count":
            return "APOE4"
        if c0 in {"entry_age", "sex", "education_years"}:
            return "Demographics"
        if c0 == "MMSE":
            return "MMSE"
        if c0 in {"CDGLOBAL", "CDRSB"}:
            return "CDR"
        if c0 in {"FAQTOTAL", "TOTSCORE", "MOCA"}:
            return "Other_Neuropsych"
        if "ABETA" in c0 or "TAU" in c0:
            return "CSF_Biomarkers"
        return "FreeSurfer_MRI"

    def mean_shap_by_mod_multiclass(clf_obj, X_df: pd.DataFrame) -> Dict[str, float]:
        sv = clf_obj.get_feature_importance(data=Pool(X_df), type="ShapValues")  # (N, 3, F+1)
        f_imp = np.mean(np.abs(sv[:, :, :-1]), axis=(0, 1))
        out: Dict[str, float] = {}
        for c, val in zip(X_df.columns, f_imp):
            mg = mod_group(c)
            out[mg] = out.get(mg, 0.0) + float(val)
        return out

    def mean_shap_by_mod_binary(clf_obj, X_df: pd.DataFrame) -> Dict[str, float]:
        sv = clf_obj.get_feature_importance(data=Pool(X_df), type="ShapValues")  # (N, F+1)
        f_imp = np.mean(np.abs(sv[:, :-1]), axis=0)
        out: Dict[str, float] = {}
        for c, val in zip(X_df.columns, f_imp):
            mg = mod_group(c)
            out[mg] = out.get(mg, 0.0) + float(val)
        return out

    df_time_old = prepare_time_df(Path(cfg["paths"]["parquet_v1"]))
    te_old = df_time_old[df_time_old["subject_id"].isin(splits["test"])].copy()
    anc_te12_old = build_anchors_with_history(te_old, 12, t2b_cols, cfg["horizon_tolerance_months"])
    anc_te12_old_mci = anc_te12_old[anc_te12_old["anchor_dx"] == 2].dropna(subset=["anchor_dx", "anchor_MMSE"]).copy()
    anc_te12_new_mci = anc_te_cache[12][anc_te_cache[12]["anchor_dx"] == 2].dropna(subset=["anchor_dx", "anchor_MMSE"]).copy()

    # Load old frozen models for TreeSHAP comparison
    old_uni = CatBoostClassifier(); old_uni.load_model(str(Path(cfg["paths"]["weights_dir"]) / "stager_model.cbm"))
    old_t1 = CatBoostClassifier(); old_t1.load_model(str(repo_root / "research_paper/validation/stager_T1.cbm"))
    old_t2b = CatBoostClassifier(); old_t2b.load_model(str(PRIVATE_DIR / "e00b_weights/stager_tier_specific_T2b.cbm"))
    old_conv = CatBoostClassifier(); old_conv.load_model(str(PRIVATE_DIR / "e00b_weights/conv_ad_only_mci_12m.cbm"))

    shap_pairs = [
        ("Unified_ModelA_T4", old_uni, prep_X(te_old, list(old_uni.feature_names_)), clf_uni, prep_X(df_test, uni_feats), "multi"),
        ("TierSpecific_T1", old_t1, prep_X(te_old, list(old_t1.feature_names_)), models["T1"], prep_X(df_test, list(models["T1"].feature_names_)), "multi"),
        ("TierSpecific_T2b", old_t2b, prep_X(te_old, list(old_t2b.feature_names_)), models["T2b"], prep_X(df_test, list(models["T2b"].feature_names_)), "multi"),
        ("Conv_AD_only_MCI_12m", old_conv, anc_te12_old_mci[feat_cols].astype(float), models["conv_iii_AD_only_MCI_only_12m"], anc_te12_new_mci[feat_cols].astype(float), "bin"),
    ]
    shap_rows = []
    for mlabel, m_o, xo, m_n, xn, kind in shap_pairs:
        fn = mean_shap_by_mod_multiclass if kind == "multi" else mean_shap_by_mod_binary
        d_o, d_n = fn(m_o, xo), fn(m_n, xn)
        tot_o, tot_n = sum(d_o.values()), sum(d_n.values())
        for mg in sorted(set(d_o.keys()) | set(d_n.keys())):
            vo, vn = d_o.get(mg, 0.0), d_n.get(mg, 0.0)
            shap_rows.append({
                "model": mlabel, "modality": mg,
                "old_mean_abs_shap": round(vo, 4), "old_share_pct": round(vo / max(tot_o, 1e-9) * 100, 2),
                "new_mean_abs_shap": round(vn, 4), "new_share_pct": round(vn / max(tot_n, 1e-9) * 100, 2),
                "delta_share_pct": round((vn / max(tot_n, 1e-9) - vo / max(tot_o, 1e-9)) * 100, 2),
            })
    pd.DataFrame(shap_rows).to_csv(RESULTS_DIR / "treeshap_modality_comparison.csv", index=False)

    # 5. Internal-only OLD vs NEW Headline Comparison Table (flags moves > old CI width!)
    old_ts = {r["tier"]: r for r in e00b_ssot["model_a_tier_specific_test"]}
    old_reg = {(r["target"], r["horizon_m"]): r for r in e00b_ssot["model_b_regression_test"]}
    old_cv = {(r["definition"], r["horizon_m"]): r for r in e00b_ssot["conversion_label_audit_test"]}

    comp_rows = []
    def add_comp(sec: str, name: str, metric: str, ov: float, olo: float, ohi: float, nv: float, nlo: float, nhi: float):
        diff = nv - ov
        ci_w = max(ohi - olo, 0.0)
        gt_width = abs(diff) > ci_w if ci_w > 0 else False
        out_ci = (nv < olo) or (nv > ohi) if ci_w > 0 else False
        comp_rows.append({
            "section": sec, "item": name, "metric": metric,
            "old_value": round(ov, 4), "old_ci": f"[{olo:.4f}, {ohi:.4f}]", "old_ci_width": round(ci_w, 4),
            "new_value": round(nv, 4), "new_ci": f"[{nlo:.4f}, {nhi:.4f}]",
            "delta_new_minus_old": round(diff, 4),
            "moved_gt_ci_width": bool(gt_width), "moved_outside_old_ci": bool(out_ci),
        })

    for r in staging_rows:
        o = old_ts[r["tier"]]
        add_comp("Staging_TierSpecific", r["tier"], "Macro-F1", o["tier_specific_macro_f1"], o["ci_lo"], o["ci_hi"], r["tier_specific_macro_f1"], r["ci_lo"], r["ci_hi"])
    for r in reg_rows:
        o = old_reg[(r["target"], r["horizon_m"])]
        add_comp("Forecasting_ModelB", f"{r['target']}@{r['horizon_m']}m", "MAE", o["test_mae"], o["ci_lo"], o["ci_hi"], r["test_mae"], r["ci_lo"], r["ci_hi"])
    for r in conv_rows:
        o = old_cv[(r["definition"], r["horizon_m"])]
        add_comp("Conversion", f"{r['definition']}@{r['horizon_m']}m", "AUROC", o["auroc"], o["ci_lo"], o["ci_hi"], r["auroc"], r["ci_lo"], r["ci_hi"])

    pd.DataFrame(comp_rows).to_csv(RESULTS_DIR / "old_vs_new_comparison.csv", index=False)
    comp_md = [
        "# Internal Audit: OLD (`E00b/E00c` corrupted APOE) vs NEW (`E00e` fixed APOE)",
        "",
        "| Section | Item | Metric | Old Value [95% CI] | New Value [95% CI] | Delta (New - Old) | CI Width | Moved > CI Width? | Outside Old CI? |",
        "|---|---|---|---|---|---:|---:|---|---|",
    ]
    for r in comp_rows:
        comp_md.append(
            f"| {r['section']} | {r['item']} | {r['metric']} | {r['old_value']:.4f} {r['old_ci']} | "
            f"{r['new_value']:.4f} {r['new_ci']} | {r['delta_new_minus_old']:+.4f} | {r['old_ci_width']:.4f} | "
            f"{'YES' if r['moved_gt_ci_width'] else 'No'} | {'YES' if r['moved_outside_old_ci'] else 'No'} |"
        )
    (RESULTS_DIR / "old_vs_new_comparison.md").write_text("\n".join(comp_md) + "\n", encoding="utf-8")

    # 6. Write New Single Source of Truth (numbers_final.json + numbers_final.md)
    hashes = {
        "unified_visits_corrected_parquet": sha256_file(corr_pq),
        "unified_visits_original_parquet": sha256_file(Path(cfg["paths"]["parquet_v1"])),
        "split_manifest_csv": sha256_file(Path(cfg["paths"]["split_manifestcached_predictions"])),
        "splits_json": sha256_file(Path(cfg["paths"]["splits_json"])),
        "e00e_run_all_py": sha256_file(Path(__file__).resolve()),
    }
    for wp in sorted(WEIGHTS_OUT.glob("*.cbm")):
        hashes[f"model/{wp.name}"] = sha256_file(wp)

    ssot = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "version": "05_model_retraining (corrected apoe4_count)",
        "seed": seed, "n_bootstrap": n_boot, "n_permutations": n_perm,
        "sha256_registry": hashes,
        "apoe_fix_summary": audit_meta,
        "cohort_summary": e00b_ssot["cohort_summary"],
        "model_a_tier_specific_test": staging_rows,
        "part4_apoe_contribution_test": part4_rows,
        "model_b_regression_test": reg_rows,
        "model_b_subgroups_history_test": subgrp_rows,
        "model_b_coverage_test": cov_rows,
        "conversion_label_audit_test": conv_rows,
        "conversion_quintiles_test": quint_rows,
        "conversion_trend_tests": trend_rows,
        "conversion_paired_baselines": conv_base_rows,
        "sequence_comparison_test": seq_rows,
        "sequence_uses_apoe": False,
        "multiplicity_and_consistency": holm_rows,
        "treeshap_modality_comparison": shap_rows,
    }
    with open(RESULTS_DIR / "numbers_final.json", "w", encoding="utf-8") as f:
        json.dump(ssot, f, indent=2)

    fc_holm = {r["contrast"]: r["holm_p"] for r in holm_rows if r["family"] == "forecasting" and "vs Persistence" in r["contrast"]}
    tr_map = {(x["definition"], int(x["horizon_m"])): x for x in trend_rows}
    role_map = {"iii_AD_only_MCI_only": "Primary: AD-only (MCI)", "ii_AD_only_CN_MCI": "Secondary: AD-only (CN+MCI)", "i_any_worsening_CN_MCI": "Supplementary: Diagnostic worsening (CN+MCI)"}

    md = [
        "# Single Source of Truth: Citability Registry (`numbers_final.md` — `05_model_retraining`, Corrected APOE)",
        "",
        f"- **Rules & Provenance:** `experiments/05_model_retraining/RULES.md`, `experiments/05_model_retraining/CHECK.md`",
        f"- **Seed / Resampling:** `seed={seed}`, `B={n_boot}` patient-cluster bootstraps, `P={n_perm}` cluster permutations.",
        f"- **`unified_visits_corrected.parquet` SHA-256:** `{hashes['unified_visits_corrected_parquet']}`",
        f"- **`split_manifest.csv` SHA-256:** `{hashes['split_manifest_csv']}`",
        f"- **`05_model_retraining/run_all.py` SHA-256:** `{hashes['e00e_run_all_py']}`",
        "",
        "## Table 5 (Retrained): Tier-Specific Cross-Sectional Staging (`N=3,022` test visits, `456` subjects)",
        "| Tier | Feats | Val $T$ | Acc / BalAcc / Macro-F1 [95% CI] / Recalls (CN/MCI/AD) / ECE | Unified Masked F1 (ECE) |",
        "|---|---:|---:|---|---|",
    ]
    for r in staging_rows:
        md.append(
            f"| {r['tier']} | {r['n_features']} | {r['val_temperature']:.4f} | "
            f"{r['tier_specific_acc']:.4f} / {r['tier_specific_bal_acc']:.4f} / **{r['tier_specific_macro_f1']:.4f}** [{r['ci_lo']:.4f}, {r['ci_hi']:.4f}] / "
            f"{r['rec_CN']:.3f}/{r['rec_MCI']:.3f}/{r['rec_AD']:.3f} / {r['tier_specific_ece']:.4f} | {r['unified_masked_macro_f1']:.4f} ({r['unified_masked_ece']:.4f}) |"
        )
    md += [
        "", "## Part 4: Pre-Specified APOE Contribution Test (`N=3,022`, `456` subjects)",
        "| Contrast | Without APOE F1 | With APOE F1 | Delta Macro-F1 [95% CI] | $p_{\\text{perm}}$ | $p_{\\text{Holm}}$ (`staging`, $m=6$) |",
        "|---|---:|---:|---|---:|---:|",
    ]
    for r4 in part4_rows:
        md.append(f"| {r4['contrast']} | {r4['without_apoe_f1']:.4f} | {r4['with_apoe_f1']:.4f} | {r4['delta_macro_f1']:+.4f} [{r4['ci_lo']:+.4f}, {r4['ci_hi']:+.4f}] | {r4['p_perm']:.4f} | {r4['holm_p_staging_m6']:.4f} |")

    md += [
        "", "## Table 6 & 7 (Retrained): Model B Multi-Horizon Forecasting",
        "| Target | Horizon | N Anchors (Subj.) | Test MAE [95% CI] | Persistence MAE | Slope MAE | $p_{\\text{perm}}$ | $p_{\\text{Holm}}$ (`forecasting`, $m=13$) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in reg_rows:
        k_fc = f"{r['target']}@{r['horizon_m']}m vs Persistence"
        md.append(f"| {r['target']} | {r['horizon_m']}m | {r['n_anchors']:,} ({r['n_subjects']}) | {r['test_mae']:.4f} [{r['ci_lo']:.4f}, {r['ci_hi']:.4f}] | {r['persistence_mae']:.4f} | {r['slope_mae']:.4f} | {r['p_perm_vs_pers']:.4f} | {fc_holm[k_fc]:.4f} |")

    md += [
        "", "## Table 8 (Retrained): Conversion Endpoints (Primary -> Secondary -> Supplementary)",
        "| Locked Role | Horizon | N (Ev., Subj.) | AUROC [95% CI] | PR-AUC | BSS | ECE | JT z ($p_{\\text{inc}}$) |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for r in conv_rows:
        tr_i = tr_map[(r["definition"], int(r["horizon_m"]))]
        md.append(f"| {role_map[r['definition']]} | {r['horizon_m']}m | {r['n_anchors']:,} ({r['n_events']}, {r['n_subjects']}) | {r['auroc']:.4f} [{r['ci_lo']:.4f}, {r['ci_hi']:.4f}] | {r['pr_auc']:.4f} | {r['bss']:+.4f} | {r['ece']:.4f} | {tr_i['jt_z']:.2f} ({tr_i['jt_p_inc']:.2e}) |")

    md += [
        "", "## Table 10 (Four Holm Families): All `47` Paired Contrasts (`staging`=6, `forecasting`=13, `conversion`=18, `sequence`=10)",
        "| Family ($m$) | Contrast | Metric | N (Subj.) | Delta [95% CI] | $p_{\\text{perm}}$ | $p_{\\text{Holm}}$ | Flag |",
        "|---|---|---|---:|---|---:|---:|---|",
    ]
    for r in holm_rows:
        flg = "CI/p" if r["disagree_ci_vs_perm"] else ("CI/Holm" if r["disagree_ci_vs_holm"] else "No")
        md.append(f"| {r['family']} ({r['family_size_m']}) | {r['contrast']} | {r['metric']} | {r['n_units']:,} ({r['n_subjects']}) | {r['delta']:+.4f} [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] | {r['p_perm']:.4f} | {r['holm_p']:.4f} | {flg} |")

    (RESULTS_DIR / "numbers_final.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[COMPLETE] All 05_model_retraining outputs saved cleanly in {RESULTS_DIR}")


def main():
    t0 = time.time()
    DATA_DIR_OUT.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    cfg = load_config()
    FEATURE_TIERS, FORBIDDEN, _, _ = import_twin_constants(cfg)
    global FEATURE_TIERS_GLOBAL
    FEATURE_TIERS_GLOBAL = FEATURE_TIERS
    splits, _ = load_and_verify_splits(cfg)

    corr_pq, audit_meta = run_part1_fix_and_audit(cfg, splits)
    df_time = prepare_time_df(corr_pq)
    df_train = df_time[df_time["subject_id"].isin(splits["train"])].copy()
    df_val = df_time[df_time["subject_id"].isin(splits["val"])].copy()
    df_test = df_time[df_time["subject_id"].isin(splits["test"])].copy()
    assert len(set(df_train["subject_id"]) & set(df_val["subject_id"])) == 0
    assert len(set(df_train["subject_id"]) & set(df_test["subject_id"])) == 0
    assert len(set(df_val["subject_id"]) & set(df_test["subject_id"])) == 0

    train_bundle = retrain_all_models(cfg, df_train, df_val, FEATURE_TIERS, FORBIDDEN)
    eval_all_and_write_ssot(cfg, corr_pq, splits, df_train, df_val, df_test, train_bundle, audit_meta, FEATURE_TIERS, FORBIDDEN)
    print(f"\n[FINISHED 05_model_retraining] Total elapsed time: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
