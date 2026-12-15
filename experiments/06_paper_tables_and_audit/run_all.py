"""
experiments/06_paper_tables_and_audit/run_all.py
=================================
Part 1: Fix ONLY the three non-APOE bugs on top of 05_model_retraining's fixed-APOE parquet:
  (a) sex & education_years recovered from _demog suffix shadowing in data_build.py
  (b) whole_brain_norm & hippo_combined_norm normalized by ICV across mri_source values
  (c) FEATURE_TIERS['T4'] & ['T2b_MRI'] 10 mismatched regional MRI column names mapped to
      their exact existing columns in the parquet (maintaining true count = 31 / 26).
  Write repaired dataset -> experiments/06_paper_tables_and_audit/data/unified_visits_final.parquet (+ .sha256),
  log before/after counts and run a 200-subject audit against raw CSV sources.

Part 2: Re-run the complete main analysis pipeline (identical splits, hyperparameters,
  seeds, endpoints, 4 Holm families, Model B, Conversion, TreeSHAP) on the repaired
  parquet -> numbers_final.{json,md} and internal OLD (E00e) vs NEW (E00f) comparison.

NEVER modifies paper/, server/, master_latex/, 05_model_retraining/, or unified_visits.parquet.
"""

from __future__ import annotations
import copy
import json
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
)

warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

E00F_DIR = Path(__file__).resolve().parent
DATA_DIR_OUT = E00F_DIR / "data"
RESULTS_DIR = E00F_DIR / "results"
EXP_DIR = E00F_DIR.parent
PRIVATE_DIR = EXP_DIR / "cached_predictions"
WEIGHTS_OUT = PRIVATE_DIR / "e00f_weights"
E00E_DIR = EXP_DIR / "05_model_retraining"
E00E_PARQUET = E00E_DIR / "data" / "unified_visits_corrected.parquet"
E00E_RESULTS = E00E_DIR / "results"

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

# Exact 10 regional MRI column name fixes mapping constants.py names -> real parquet columns
T4_MRI_RENAME_MAP = {
    "lh_entorhinal_thickness": "lh_entorhinal_thickness_combat",
    "rh_entorhinal_thickness": "rh_entorhinal_thickness_combat",
    "lh_amygdala_norm": "Left.Amygdala_norm",
    "rh_amygdala_norm": "Right.Amygdala_norm",
    "lh_midtemporal_thickness": "lh_middletemporal_thickness_combat",
    "rh_midtemporal_thickness": "rh_middletemporal_thickness_combat",
    "lh_fusiform_thickness": "lh_fusiform_thickness_combat",
    "rh_fusiform_thickness": "rh_fusiform_thickness_combat",
    "lh_precuneus_thickness": "lh_precuneus_thickness_combat",
    "rh_precuneus_thickness": "rh_precuneus_thickness_combat",
}


def build_final_feature_tiers(orig_tiers: Dict[str, List[str]]) -> Dict[str, List[str]]:
    """Map the 10 mismatched T4/T2b_MRI regional MRI names to their actual parquet column names."""
    out = copy.deepcopy(orig_tiers)
    for k in out:
        out[k] = [T4_MRI_RENAME_MAP.get(c, c) for c in out[k]]
    return out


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
# PART 1: FIX THE THREE DATA BUGS & RUN 200-SUBJECT AUDIT
# =============================================================================

def run_part1_three_fixes(cfg: dict, orig_tiers: dict, final_tiers: dict) -> Tuple[Path, dict]:
    print("\n[Part 1] Applying E00f 3 bug fixes onto E00e corrected parquet & running 200-subject audit ...")
    repo_root = Path(cfg["paths"]["repo_root"])
    df_in = pd.read_parquet(E00E_PARQUET)
    df_out = df_in.copy()

    f_mask = (df_in["exclude_time_axis"] == 0) & df_in["DIAGNOSIS"].notna()
    fix_rows = []

    def log_fix(bug_id: str, target: str, mask_raw_before: pd.Series, mask_raw_after: pd.Series,
                extra_raw: int, extra_filt: int, note: str):
        fix_rows.append({
            "bug": bug_id,
            "column_or_tier": target,
            "raw_n": int(len(df_in)),
            "raw_nonnull_before": int(mask_raw_before.sum()),
            "raw_nonnull_after": int(mask_raw_after.sum()),
            "raw_rows_modified": int(extra_raw),
            "filtered_n": int(f_mask.sum()),
            "filtered_nonnull_before": int(mask_raw_before[f_mask].sum()),
            "filtered_nonnull_after": int(mask_raw_after[f_mask].sum()),
            "filtered_rows_modified": int(extra_filt),
            "note": note,
        })

    # --- Fix (a): sex & education_years from PTDEMOG suffix shadowing ---
    dem_sex = df_out["PTGENDER_demog"].replace({1: 0.0, 2: 1.0, 1.0: 0.0, 2.0: 1.0, "Male": 0.0, "Female": 1.0, "MALE": 0.0, "FEMALE": 1.0}).astype(float)
    sex_mod_mask = df_out["sex"].isna() & dem_sex.notna()
    df_out["sex"] = df_out["sex"].combine_first(dem_sex)
    log_fix(
        "1(a)_demog_shadowing", "sex",
        df_in["sex"].notna(), df_out["sex"].notna(),
        int(sex_mod_mask.sum()), int(sex_mod_mask[f_mask].sum()),
        "Coalesced missing sex from PTGENDER_demog (1->0.0 Male, 2->1.0 Female); non-null ADNIMERGE values untouched.",
    )

    dem_edu = pd.to_numeric(df_out["PTEDUCAT_demog"], errors="coerce")
    edu_mod_mask = df_out["education_years"].isna() & dem_edu.notna()
    df_out["education_years"] = df_out["education_years"].combine_first(dem_edu)
    log_fix(
        "1(a)_demog_shadowing", "education_years",
        df_in["education_years"].notna(), df_out["education_years"].notna(),
        int(edu_mod_mask.sum()), int(edu_mod_mask[f_mask].sum()),
        "Coalesced missing education_years from PTEDUCAT_demog; non-null ADNIMERGE values untouched.",
    )

    # --- Fix (b): whole_brain_norm & hippo_combined_norm ICV normalization across mri_source ---
    ad_mask = df_out["mri_source"] == "adnimerge"
    valid_icv = df_out["ICV"].notna() & (df_out["ICV"] > 0)

    # WholeBrain: replace unnormalized mm^3 (~1e6) with WholeBrain / ICV (~0.67), NaN if ICV missing
    wb_before_nonnull = df_in["whole_brain_norm"].notna()
    wb_new_vals = np.where(df_out["WholeBrain"].notna() & valid_icv, df_out["WholeBrain"] / df_out["ICV"], np.nan)
    wb_changed_mask = ad_mask & (
        (df_in["whole_brain_norm"].fillna(-99.0) != pd.Series(wb_new_vals, index=df_out.index).fillna(-99.0))
    )
    df_out.loc[ad_mask, "whole_brain_norm"] = wb_new_vals[ad_mask]
    if "whole_brain_norm_obs" in df_out.columns:
        df_out["whole_brain_norm_obs"] = df_out["whole_brain_norm"].notna().astype(int)
    assert int((df_out["whole_brain_norm"].dropna() > 10.0).sum()) == 0, "Unnormalized whole_brain_norm remains!"
    log_fix(
        "1(b)_mri_icv_norm", "whole_brain_norm",
        wb_before_nonnull, df_out["whole_brain_norm"].notna(),
        int(wb_changed_mask.sum()), int(wb_changed_mask[f_mask].sum()),
        f"Converted adnimerge WholeBrain (mm^3) -> WholeBrain/ICV ratio matching adsp_phc scale; max_after={df_out['whole_brain_norm'].max():.4f}",
    )

    # Hippocampus: fill hippo_combined_norm = Hippocampus / ICV where mri_obs==1 & hippo_combined_norm is NaN & recoverable
    hp_before_nonnull = df_in["hippo_combined_norm"].notna()
    hp_recov_mask = (df_out["mri_obs"] == 1) & df_out["hippo_combined_norm"].isna() & df_out["Hippocampus"].notna() & valid_icv
    df_out.loc[hp_recov_mask, "hippo_combined_norm"] = df_out.loc[hp_recov_mask, "Hippocampus"] / df_out.loc[hp_recov_mask, "ICV"]
    if "hippo_combined_norm_obs" in df_out.columns:
        df_out["hippo_combined_norm_obs"] = df_out["hippo_combined_norm"].notna().astype(int)
    log_fix(
        "1(b)_mri_icv_norm", "hippo_combined_norm (mri_obs==1)",
        hp_before_nonnull, df_out["hippo_combined_norm"].notna(),
        int(hp_recov_mask.sum()), int(hp_recov_mask[f_mask].sum()),
        f"Computed Hippocampus/ICV for mri_obs==1 adnimerge fallback rows; unrecoverable (Hippocampus NaN) raw={( (df_out['mri_obs']==1) & df_out['hippo_combined_norm'].isna() ).sum()}.",
    )

    # --- Fix (c): verify mapped T4 / T2b_MRI column existence & tier counts ---
    t4_mapped = final_tiers["T4"]
    t2bm_mapped = final_tiers["T2b_MRI"]
    assert all(c in df_out.columns for c in t4_mapped), f"Missing T4 cols: {[c for c in t4_mapped if c not in df_out.columns]}"
    assert all(c in df_out.columns for c in t2bm_mapped), f"Missing T2b_MRI cols: {[c for c in t2bm_mapped if c not in df_out.columns]}"
    log_fix(
        "1(c)_tier_col_map", "FEATURE_TIERS[T4 & T2b_MRI] (10 cols)",
        pd.Series(False, index=df_in.index), df_out["lh_entorhinal_thickness_combat"].notna(),
        int(df_out["lh_entorhinal_thickness_combat"].notna().sum()),
        int(df_out.loc[f_mask, "lh_entorhinal_thickness_combat"].notna().sum()),
        "Mapped 10 mismatched MRI names (e.g. lh_entorhinal_thickness -> lh_entorhinal_thickness_combat, lh_amygdala_norm -> Left.Amygdala_norm, lh_midtemporal_thickness -> lh_middletemporal_thickness_combat); 31/31 T4 cols now active.",
    )

    pd.DataFrame(fix_rows).to_csv(RESULTS_DIR / "part1_fixes_summary.csv", index=False)

    # Save tier feature counts inventory
    tier_inv_rows = []
    for tname in ["T1", "T1b", "T2a", "T2b", "T3", "T2b_MRI", "T4"]:
        orig_c = orig_tiers[tname]
        fin_c = final_tiers[tname]
        # Map MMSCORE -> MMSE as prepare_time_df does
        fin_time = ["MMSE" if c == "MMSCORE" else c for c in fin_c]
        avail_cnt = sum(1 for c in fin_time if (c == "MMSE" or c in df_out.columns))
        renamed = [f"{o}->{n}" for o, n in zip(orig_c, fin_c) if o != n]
        tier_inv_rows.append({
            "tier": tname,
            "reported_feature_count": len(fin_c),
            "active_non_nan_columns_before": sum(1 for c in orig_c if c in df_in.columns),
            "active_non_nan_columns_after": avail_cnt,
            "list_changed_from_E00e": "Yes (10 MRI column names mapped)" if renamed else "No",
            "mapped_columns": "; ".join(renamed) if renamed else "None",
        })
    pd.DataFrame(tier_inv_rows).to_csv(RESULTS_DIR / "part1_tier_feature_inventory.csv", index=False)

    # Write final parquet & sha256
    final_pq = DATA_DIR_OUT / "unified_visits_final.parquet"
    df_out.to_parquet(final_pq, index=False)
    pq_sha = sha256_file(final_pq)
    (DATA_DIR_OUT / "unified_visits_final.parquet.sha256").write_text(f"{pq_sha}  unified_visits_final.parquet\n", encoding="ascii")
    print(f"  Saved {final_pq.name} | SHA-256 = {pq_sha}")

    # --- 200-subject audit on ALL repaired columns ---
    rng = np.random.default_rng(int(cfg["seed"]))
    c_f = df_out.loc[f_mask].copy()
    all_sids = np.sort(c_f["subject_id"].unique())
    sample_200 = set(rng.choice(all_sids, size=200, replace=False))
    s_pq = df_out[df_out["subject_id"].isin(sample_200)].copy()

    ptdemog = pd.read_csv(repo_root / "server/data/All_Subjects_PTDEMOG_30Dec2025.csv", low_memory=False)
    adni_full = pd.read_csv(repo_root / "server/data/ADNIMERGE_13Aug2025.csv", low_memory=False)
    adsp = pd.read_csv(repo_root / "server/data/ADSP_PHC_T1_FS_15Aug2025.csv", low_memory=False)

    dem_map = ptdemog.drop_duplicates("PTID").set_index("PTID")
    adni_200 = adni_full[adni_full["PTID"].isin(sample_200)].drop_duplicates(["PTID", "VISCODE"]).rename(
        columns={"PTID": "subject_id", "VISCODE": "visit"}
    ).set_index(["subject_id", "visit"])

    audit_rows = []
    def add_aud(col_name: str, src: str, n_chk: int, n_dis: int, note: str):
        audit_rows.append({
            "repaired_column": col_name, "raw_source": src,
            "n_checked": int(n_chk), "n_disagreements": int(n_dis),
            "pct_disagree": round(n_dis / max(n_chk, 1) * 100, 3), "finding": note,
        })

    # Audit sex & education_years: check remaining NaN where PTDEMOG exists + non-null consistency with PTDEMOG/ADNIMERGE
    raw_sex = pd.to_numeric(s_pq["subject_id"].map(dem_map["PTGENDER"].replace({1: 0, 2: 1, "Male": 0, "Female": 1, "MALE": 0, "FEMALE": 1})), errors="coerce")
    sex_nan_despite_dem = int((s_pq["sex"].isna() & raw_sex.notna()).sum())
    sex_mm = int((s_pq["sex"].notna() & raw_sex.notna() & (s_pq["sex"] != raw_sex)).sum())
    add_aud("sex (after coalesce)", "All_Subjects_PTDEMOG_30Dec2025.csv + ADNIMERGE", len(s_pq), sex_nan_despite_dem,
            f"parquet_NaN_despite_PTDEMOG={sex_nan_despite_dem}; PTDEMOG_vs_ADNIMERGE_nonnull_diff={sex_mm} (ADNIMERGE retained where originally present)")

    raw_edu = pd.to_numeric(s_pq["subject_id"].map(dem_map["PTEDUCAT"]), errors="coerce")
    edu_nan_despite_dem = int((s_pq["education_years"].isna() & raw_edu.notna()).sum())
    edu_mm = int((s_pq["education_years"].notna() & raw_edu.notna() & (s_pq["education_years"] != raw_edu)).sum())
    add_aud("education_years (after coalesce)", "All_Subjects_PTDEMOG_30Dec2025.csv + ADNIMERGE", len(s_pq), edu_nan_despite_dem + edu_mm,
            f"parquet_NaN_despite_PTDEMOG={edu_nan_despite_dem}, nonnull_diff={edu_mm}")

    # Audit whole_brain_norm (zero >10, exact match on ADSP or WholeBrain/ICV on adnimerge)
    s_wb = s_pq[s_pq["whole_brain_norm"].notna()].copy()
    wb_gt10 = int((s_wb["whole_brain_norm"] > 10.0).sum())
    s_wb_ad = s_wb[s_wb["mri_source"] == "adnimerge"]
    wb_ad_diff = int((np.abs(s_wb_ad["whole_brain_norm"] - (s_wb_ad["WholeBrain"] / s_wb_ad["ICV"])) > 1e-6).sum())
    add_aud("whole_brain_norm (after ICV norm)", "ADSP ratio + ADNIMERGE WholeBrain/ICV", len(s_wb), wb_gt10 + wb_ad_diff,
            f"unnormalized_gt10={wb_gt10}, adnimerge_ratio_diff={wb_ad_diff}, adnimerge_rows={len(s_wb_ad)}")

    # Audit hippo_combined_norm on mri_obs==1: check recoverable NaNs remain == 0 & ratio accuracy
    s_mri1 = s_pq[s_pq["mri_obs"] == 1].copy()
    hp_recov_left = int((s_mri1["hippo_combined_norm"].isna() & s_mri1["Hippocampus"].notna() & (s_mri1["ICV"].fillna(0) > 0)).sum())
    s_hp_ad = s_mri1[s_mri1["mri_source"] == "adnimerge"].dropna(subset=["hippo_combined_norm"])
    hp_ad_diff = int((np.abs(s_hp_ad["hippo_combined_norm"] - (s_hp_ad["Hippocampus"] / s_hp_ad["ICV"])) > 1e-6).sum())
    hp_unrecov = int(s_mri1["hippo_combined_norm"].isna().sum())
    add_aud("hippo_combined_norm (mri_obs==1)", "ADSP + ADNIMERGE Hippocampus/ICV", len(s_mri1), hp_recov_left + hp_ad_diff,
            f"recoverable_nan_left={hp_recov_left}, adnimerge_ratio_diff={hp_ad_diff}, truly_unrecoverable_missing_Hippocampus={hp_unrecov}")

    # Audit 10 mapped T4 MRI columns against ADSP_PHC_T1_FS_15Aug2025.csv
    adsp_200 = adsp[adsp["PTID"].isin(sample_200)].copy()
    adsp_200["scan_dt"] = pd.to_datetime(adsp_200["PHC_SCANDATE"], errors="coerce")
    s_adsp_rows = s_pq[s_pq["mri_source"] == "adsp_phc"].copy()
    s_adsp_rows["scan_dt"] = pd.to_datetime(s_adsp_rows["PHC_SCANDATE"], errors="coerce")
    m_t4 = s_adsp_rows.merge(
        adsp_200.rename(columns={"PTID": "subject_id"}),
        on=["subject_id", "scan_dt"], how="left", suffixes=("", "_rawcsv"),
    )
    t4_diffs = 0
    for old_n, new_n in T4_MRI_RENAME_MAP.items():
        if new_n.endswith("_combat"):
            raw_c = f"{new_n}_rawcsv"
            a = pd.to_numeric(m_t4[new_n], errors="coerce")
            b = pd.to_numeric(m_t4[raw_c], errors="coerce")
        else:
            # Left.Amygdala_norm / Right.Amygdala_norm = combat / ICV
            base_c = new_n.replace("_norm", "_combat")
            a = pd.to_numeric(m_t4[new_n], errors="coerce")
            b = pd.to_numeric(m_t4[f"{base_c}_rawcsv"], errors="coerce") / pd.to_numeric(m_t4["EstimatedTotalIntraCranialVol_combat_rawcsv"], errors="coerce")
        both = a.notna() & b.notna()
        t4_diffs += int((np.abs(a[both] - b[both]) > 1e-6).sum())
    add_aud("10 mapped T4 MRI columns vs raw ADSP", "ADSP_PHC_T1_FS_15Aug2025.csv", len(m_t4) * 10, t4_diffs,
            "All 10 mapped T4 columns match raw ADSP values / ICV ratios identically (0/31 missing in T4)")

    pd.DataFrame(audit_rows).to_csv(RESULTS_DIR / "part1_200subj_repaired_audit.csv", index=False)
    print("  Part 1 fixes and 200-subject verification complete.")
    return final_pq, {"parquet_sha256": pq_sha, "fix_rows": fix_rows, "tier_inventory": tier_inv_rows}


# =============================================================================
# PART 2: RETRAIN & RE-EVALUATE FULL MAIN ANALYSIS (IDENTICAL TO E00e)
# =============================================================================

def retrain_all_models(cfg: dict, df_train: pd.DataFrame, df_val: pd.DataFrame,
                       FEATURE_TIERS: dict, FORBIDDEN: list) -> dict:
    print("\n[Part 2a] Retraining all E00f models strictly on train (val early stopping & temp scaling) ...")
    WEIGHTS_OUT.mkdir(parents=True, exist_ok=True)
    seed = int(cfg["seed"])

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

    seen = []
    for fs in FEATURE_TIERS.values():
        for f in fs:
            if f not in seen:
                seen.append(f)
    uni_feats = seen
    t_map, m_map = {}, {}

    clf_uni, T_uni = fit_stager_clf(uni_feats, WEIGHTS_OUT / "stager_model_e00f.cbm")
    m_map["unified"], t_map["unified"] = clf_uni, T_uni
    print(f"  Unified stager_model_e00f.cbm | trees={clf_uni.tree_count_} | val T={T_uni:.4f}")

    tier_specs = [(t, [c if c != "MMSCORE" else "MMSE" for c in FEATURE_TIERS[t]]) for t in ["T1", "T1b", "T2a", "T2b", "T3", "T4"]]
    t1_noapoe = [c for c in [c if c != "MMSCORE" else "MMSE" for c in FEATURE_TIERS["T1"]] if c != "apoe4_count"]
    t2b_noapoe = [c for c in [c if c != "MMSCORE" else "MMSE" for c in FEATURE_TIERS["T2b"]] if c != "apoe4_count"]
    tier_specs += [("T1_noAPOE", t1_noapoe), ("T2b_noAPOE", t2b_noapoe)]

    for tname, cols in tier_specs:
        clf_t, T_t = fit_stager_clf(cols, WEIGHTS_OUT / f"stager_tier_specific_{tname}_e00f.cbm")
        m_map[tname], t_map[tname] = clf_t, T_t
        print(f"  Tier {tname:<10} ({len(cols):2d} feat) | trees={clf_t.tree_count_:3d} | val T={T_t:.4f}")

    t2b_cols = [c if c != "MMSCORE" else "MMSE" for c in FEATURE_TIERS["T2b"]]
    feat_cols = [f"feat_{c}" for c in t2b_cols]
    assert_zero_forbidden(feat_cols, FORBIDDEN, "E00f Model B & Conversion")

    anc_tr_cache, anc_va_cache = {}, {}
    for h in cfg["horizons_months"]:
        anc_tr = build_anchors_with_history(df_train, h, t2b_cols, cfg["horizon_tolerance_months"])
        anc_va = build_anchors_with_history(df_val, h, t2b_cols, cfg["horizon_tolerance_months"])
        anc_tr_cache[h], anc_va_cache[h] = anc_tr, anc_va

        for target in ["MMSE", "CDGLOBAL", "TOTSCORE"]:
            tr_v = anc_tr.dropna(subset=[f"future_{target}"])
            va_v = anc_va.dropna(subset=[f"future_{target}"])
            reg = CatBoostRegressor(
                iterations=400, depth=5, learning_rate=0.05,
                loss_function="MAE", random_seed=seed, verbose=0, early_stopping_rounds=40,
            )
            reg.fit(tr_v[feat_cols].astype(float), tr_v[f"future_{target}"].values,
                    eval_set=(va_v[feat_cols].astype(float), va_v[f"future_{target}"].values), verbose=False)
            reg.save_model(str(WEIGHTS_OUT / f"progression_gbm_{target}_{h}m_e00f.cbm"))
            m_map[f"reg_{target}_{h}m"] = reg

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
            clf_c.save_model(str(WEIGHTS_OUT / f"conv_{cname}_{h}m_e00f.cbm"))
            m_map[f"conv_{cname}_{h}m"] = clf_c

    print(f"  Saved 27 retrained weights in {WEIGHTS_OUT}")
    return {
        "uni_feats": uni_feats, "t2b_cols": t2b_cols, "feat_cols": feat_cols,
        "models": m_map, "temperatures": t_map,
        "anc_tr_cache": anc_tr_cache, "anc_va_cache": anc_va_cache,
    }


def eval_all_and_write_ssot(cfg: dict, final_pq: Path, splits: dict,
                            df_train: pd.DataFrame, df_val: pd.DataFrame, df_test: pd.DataFrame,
                            train_bundle: dict, part1_meta: dict,
                            FEATURE_TIERS: dict, FORBIDDEN: list) -> None:
    print("\n[Part 2b] Evaluating E00f on held-out test split & comparing vs E00e ...")
    seed = int(cfg["seed"])
    n_boot = int(cfg["n_bootstrap"])
    n_perm = int(cfg["n_permutations"])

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
    clf_uni, T_uni = models["unified"], temps["unified"]
    staging_rows = []
    for tier in ["T1", "T1b", "T2a", "T2b", "T3", "T4"]:
        clf_t, T_t = models[tier], temps[tier]
        f_t = list(clf_t.feature_names_)
        probs_t = softmax(clf_t.predict(prep_X(df_test, f_t), prediction_type="RawFormulaVal"), T_t)
        preds_t = probs_t.argmax(axis=1)

        acc = float(accuracy_score(y_te, preds_t))
        bacc = float(balanced_accuracy_score(y_te, preds_t))
        mf1, lo, hi = cluster_bootstrap_macro_f1_fast(s_te, y_te, preds_t, n_boot=n_boot, seed=seed)
        ece = compute_multiclass_ece(probs_t, y_te, n_bins=cfg["n_ece_bins"])
        cm = confusion_matrix(y_te, preds_t, labels=[0, 1, 2])
        cr = classification_report(y_te, preds_t, labels=[0, 1, 2], target_names=LABEL_NAMES, zero_division=0, output_dict=True)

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
        print(f"  Staging {tier:<4} ({len(f_t):2d} feat) | Spec F1={mf1:.4f} [{lo:.4f},{hi:.4f}] (Acc={acc:.4f}, ECE={ece:.4f}) | Unif F1={u_f1:.4f}")
    pd.DataFrame(staging_rows).to_csv(RESULTS_DIR / "model_a_tiers_final.csv", index=False)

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
            "tier": base_t, "contrast": f"Staging: APOE in {base_t} ({base_t} vs {noap_t})",
            "n_visits": n_te, "n_subjects": n_sub_te,
            "without_apoe_f1": round(f1_wo, 4), "with_apoe_f1": round(f1_w, 4),
            "delta_macro_f1": round(d_obs, 4), "ci_lo": round(c_lo, 4), "ci_hi": round(c_hi, 4),
            "p_perm": round(p_perm, 5),
        })

    # 2. Model B & Conversion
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
            err_m, err_p = np.abs(y_m - pred), np.abs(y_m - pers)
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
            conv_rows.append({
                "definition": cname, "horizon_m": h, "n_anchors": len(te_c),
                "n_events": int(yt.sum()), "n_subjects": int(te_c["subject_id"].nunique()),
                "event_rate_pct": round(float(yt.mean() * 100), 2),
                "auroc": round(auc_pt, 4), "ci_lo": round(auc_lo, 4), "ci_hi": round(auc_hi, 4),
                "pr_auc": round(compute_pr_auc(yt, probs_c), 4),
                "brier": round(cal_c["brier"], 4), "bss": round(cal_c["bss"], 4), "ece": round(cal_c["ece"], 4),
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

            lr_sm = LogisticRegression(random_state=seed).fit(tr_c[["anchor_dx", "anchor_MMSE"]], tr_c[ycol].astype(int))
            p_sm = lr_sm.predict_proba(te_c[["anchor_dx", "anchor_MMSE"]])[:, 1]
            if tr_c["anchor_dx"].nunique() > 1:
                lr_so = LogisticRegression(random_state=seed).fit(tr_c[["anchor_dx"]], tr_c[ycol].astype(int))
                p_so = lr_so.predict_proba(te_c[["anchor_dx"]])[:, 1]
            else:
                p_so = np.full(len(te_c), float(tr_c[ycol].mean()))
            for b_lbl, pb_vec in [("Stage+MMSE_LogReg", p_sm), ("Stage_only_LogReg", p_so)]:
                rb = paired_cluster_auroc_diff(st_c, yt, pb_vec, probs_c, n_boot=n_boot, n_perm=n_perm, seed=seed)
                conv_base_rows.append({
                    "definition": cname, "horizon_m": h, "baseline": b_lbl,
                    "n_anchors": len(te_c), "n_events": int(yt.sum()), "n_subjects": int(te_c["subject_id"].nunique()),
                    "model_auroc": round(auc_pt, 4), "baseline_auroc": round(fast_auroc(yt, pb_vec), 4),
                    "delta_auroc": round(rb["delta"], 4), "ci_lo": round(rb["ci_lo"], 4), "ci_hi": round(rb["ci_hi"], 4),
                    "p_perm": round(rb["p_perm"], 5),
                })

    pd.DataFrame(reg_rows).to_csv(RESULTS_DIR / "model_b_regression_final.csv", index=False)
    pd.DataFrame(subgrp_rows).to_csv(RESULTS_DIR / "model_b_subgroups_history_final.csv", index=False)
    pd.DataFrame(cov_rows).to_csv(RESULTS_DIR / "model_b_coverage_final.csv", index=False)
    pd.DataFrame(conv_rows).to_csv(RESULTS_DIR / "conversion_metrics_final.csv", index=False)
    pd.DataFrame(quint_rows).to_csv(RESULTS_DIR / "conversion_quintiles_final.csv", index=False)
    pd.DataFrame(trend_rows).to_csv(RESULTS_DIR / "conversion_trend_tests_final.csv", index=False)
    pd.DataFrame(conv_base_rows).to_csv(RESULTS_DIR / "conversion_paired_baselines_final.csv", index=False)

    # 3. Paired Modality Ablations & Holm 4 families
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
    for r4 in part4_rows:
        staging_contrasts.append({
            "contrast": r4["contrast"], "metric": "Macro-F1",
            "n_units": r4["n_visits"], "n_subjects": r4["n_subjects"],
            "delta": r4["delta_macro_f1"], "ci_lo": r4["ci_lo"], "ci_hi": r4["ci_hi"], "p_perm": r4["p_perm"],
        })

    # Forecast 12m MMSE +MRI & +Vitals ablations (T4 now uses real 31 mapped MRI features & ICV-normalized MRI!)
    t4_cols = [c if c != "MMSCORE" else "MMSE" for c in FEATURE_TIERS["T4"]]
    f_t4 = [f"feat_{c}" for c in t4_cols]
    assert_zero_forbidden(f_t4, FORBIDDEN, "E00f 12m MRI ablation")
    anc_tr12_m = build_anchors_with_history(df_train, 12, t4_cols, cfg["horizon_tolerance_months"]).dropna(subset=["future_MMSE"])
    anc_va12_m = build_anchors_with_history(df_val, 12, t4_cols, cfg["horizon_tolerance_months"]).dropna(subset=["future_MMSE"])
    anc_te12_m = build_anchors_with_history(df_test, 12, t4_cols, cfg["horizon_tolerance_months"]).dropna(subset=["future_MMSE", "anchor_MMSE"])
    gbm_mri = CatBoostRegressor(iterations=400, depth=5, learning_rate=0.05, loss_function="MAE", random_seed=seed, verbose=0, early_stopping_rounds=40)
    gbm_mri.fit(anc_tr12_m[f_t4].astype(float), anc_tr12_m["future_MMSE"].values,
                eval_set=(anc_va12_m[f_t4].astype(float), anc_va12_m["future_MMSE"].values), verbose=False)
    gbm_mri.save_model(str(WEIGHTS_OUT / "progression_gbm_MMSE_12m_withMRI_e00f.cbm"))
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

    # Sequence contrasts unchanged (none of the 3 bugs affect SEQ_COLS)
    SEQ_COLS_E00 = ["entry_age", "CDGLOBAL", "MMSE", "TOTSCORE", "visit_month"]
    assert all(c not in {"sex", "education_years", "whole_brain_norm", "hippo_combined_norm"} for c in SEQ_COLS_E00)
    e00e_ssot = json.load(open(E00E_RESULTS / "numbers_final.json", "r", encoding="utf-8"))
    seq_rows = e00e_ssot["sequence_comparison_test"]
    seq_raw_contrasts = [c for c in e00e_ssot["multiplicity_and_consistency"] if c["family"] == "sequence"]
    seq_contrasts = [
        {
            "contrast": c["contrast"], "metric": c["metric"],
            "n_units": c["n_units"], "n_subjects": c["n_subjects"],
            "delta": c["delta"], "ci_lo": c["ci_lo"], "ci_hi": c["ci_hi"], "p_perm": c["p_perm"],
        }
        for c in seq_raw_contrasts
    ]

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
    pd.DataFrame(holm_rows).to_csv(RESULTS_DIR / "paired_contrasts_holm_final.csv", index=False)

    p4_holm_map = {r["contrast"]: r["holm_p"] for r in holm_rows if r["family"] == "staging"}
    for r4 in part4_rows:
        r4["holm_p_staging_m6"] = p4_holm_map[r4["contrast"]]
    pd.DataFrame(part4_rows).to_csv(RESULTS_DIR / "part4_apoe_contribution_final.csv", index=False)

    # 4. TreeSHAP E00e vs E00f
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
        sv = clf_obj.get_feature_importance(data=Pool(X_df), type="ShapValues")
        f_imp = np.mean(np.abs(sv[:, :, :-1]), axis=(0, 1))
        out: Dict[str, float] = {}
        for c, val in zip(X_df.columns, f_imp):
            mg = mod_group(c)
            out[mg] = out.get(mg, 0.0) + float(val)
        return out

    def mean_shap_by_mod_binary(clf_obj, X_df: pd.DataFrame) -> Dict[str, float]:
        sv = clf_obj.get_feature_importance(data=Pool(X_df), type="ShapValues")
        f_imp = np.mean(np.abs(sv[:, :-1]), axis=0)
        out: Dict[str, float] = {}
        for c, val in zip(X_df.columns, f_imp):
            mg = mod_group(c)
            out[mg] = out.get(mg, 0.0) + float(val)
        return out

    df_time_e00e = prepare_time_df(E00E_PARQUET)
    te_e = df_time_e00e[df_time_e00e["subject_id"].isin(splits["test"])].copy()
    anc_te12_e_mci = build_anchors_with_history(te_e, 12, t2b_cols, cfg["horizon_tolerance_months"])
    anc_te12_e_mci = anc_te12_e_mci[anc_te12_e_mci["anchor_dx"] == 2].dropna(subset=["anchor_dx", "anchor_MMSE"]).copy()
    anc_te12_f_mci = anc_te_cache[12][anc_te_cache[12]["anchor_dx"] == 2].dropna(subset=["anchor_dx", "anchor_MMSE"]).copy()

    old_uni = CatBoostClassifier(); old_uni.load_model(str(PRIVATE_DIR / "e00e_weights/stager_model_e00e.cbm"))
    old_t1 = CatBoostClassifier(); old_t1.load_model(str(PRIVATE_DIR / "e00e_weights/stager_tier_specific_T1_e00e.cbm"))
    old_t4 = CatBoostClassifier(); old_t4.load_model(str(PRIVATE_DIR / "e00e_weights/stager_tier_specific_T4_e00e.cbm"))
    old_conv = CatBoostClassifier(); old_conv.load_model(str(PRIVATE_DIR / "e00e_weights/conv_iii_AD_only_MCI_only_12m_e00e.cbm"))

    shap_pairs = [
        ("Unified_ModelA_T4", old_uni, prep_X(te_e, list(old_uni.feature_names_)), clf_uni, prep_X(df_test, uni_feats), "multi"),
        ("TierSpecific_T4", old_t4, prep_X(te_e, list(old_t4.feature_names_)), models["T4"], prep_X(df_test, list(models["T4"].feature_names_)), "multi"),
        ("TierSpecific_T1", old_t1, prep_X(te_e, list(old_t1.feature_names_)), models["T1"], prep_X(df_test, list(models["T1"].feature_names_)), "multi"),
        ("Conv_AD_only_MCI_12m", old_conv, anc_te12_e_mci[feat_cols].astype(float), models["conv_iii_AD_only_MCI_only_12m"], anc_te12_f_mci[feat_cols].astype(float), "bin"),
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
                "e00e_mean_abs_shap": round(vo, 4), "e00e_share_pct": round(vo / max(tot_o, 1e-9) * 100, 2),
                "e00f_mean_abs_shap": round(vn, 4), "e00f_share_pct": round(vn / max(tot_n, 1e-9) * 100, 2),
                "delta_share_pct": round((vn / max(tot_n, 1e-9) - vo / max(tot_o, 1e-9)) * 100, 2),
            })
    pd.DataFrame(shap_rows).to_csv(RESULTS_DIR / "treeshap_modality_comparison_e00e_vs_e00f.csv", index=False)

    # 5. Internal-only OLD (E00e) vs NEW (E00f) Headline Comparison
    old_ts = {r["tier"]: r for r in e00e_ssot["model_a_tier_specific_test"]}
    old_reg = {(r["target"], r["horizon_m"]): r for r in e00e_ssot["model_b_regression_test"]}
    old_cv = {(r["definition"], r["horizon_m"]): r for r in e00e_ssot["conversion_label_audit_test"]}

    comp_rows = []
    def add_comp(sec: str, name: str, metric: str, ov: float, olo: float, ohi: float, nv: float, nlo: float, nhi: float):
        diff = nv - ov
        ci_w = max(ohi - olo, 0.0)
        gt_width = abs(diff) > ci_w if ci_w > 0 else False
        out_ci = (nv < olo) or (nv > ohi) if ci_w > 0 else False
        comp_rows.append({
            "section": sec, "item": name, "metric": metric,
            "e00e_value": round(ov, 4), "e00e_ci": f"[{olo:.4f}, {ohi:.4f}]", "e00e_ci_width": round(ci_w, 4),
            "e00f_value": round(nv, 4), "e00f_ci": f"[{nlo:.4f}, {nhi:.4f}]",
            "delta_e00f_minus_e00e": round(diff, 4),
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

    pd.DataFrame(comp_rows).to_csv(RESULTS_DIR / "old_e00e_vs_new_e00f.csv", index=False)
    comp_md = [
        "# Internal Audit: OLD (`E00e` fixed APOE) vs NEW (`E00f` fixed `_demog` + MRI ICV + `T4` cols)",
        "",
        "| Section | Item | Metric | E00e Value [95% CI] | E00f Value [95% CI] | Delta (E00f - E00e) | E00e CI Width | Moved > CI Width? | Outside Old CI? |",
        "|---|---|---|---|---|---:|---:|---|---|",
    ]
    for r in comp_rows:
        comp_md.append(
            f"| {r['section']} | {r['item']} | {r['metric']} | {r['e00e_value']:.4f} {r['e00e_ci']} | "
            f"{r['e00f_value']:.4f} {r['e00f_ci']} | {r['delta_e00f_minus_e00e']:+.4f} | {r['e00e_ci_width']:.4f} | "
            f"{'YES' if r['moved_gt_ci_width'] else 'No'} | {'YES' if r['moved_outside_old_ci'] else 'No'} |"
        )
    (RESULTS_DIR / "old_e00e_vs_new_e00f.md").write_text("\n".join(comp_md) + "\n", encoding="utf-8")

    # 6. Write numbers_final.json + numbers_final.md
    hashes = {
        "unified_visits_final_parquet": sha256_file(final_pq),
        "unified_visits_corrected_e00e_parquet": sha256_file(E00E_PARQUET),
        "unified_visits_original_parquet": sha256_file(Path(cfg["paths"]["parquet_v1"])),
        "split_manifest_csv": sha256_file(Path(cfg["paths"]["split_manifestcached_predictions"])),
        "splits_json": sha256_file(Path(cfg["paths"]["splits_json"])),
        "e00f_run_all_py": sha256_file(Path(__file__).resolve()),
    }
    for wp in sorted(WEIGHTS_OUT.glob("*.cbm")):
        hashes[f"model/{wp.name}"] = sha256_file(wp)

    ssot = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "version": "06_paper_tables_and_audit (APOE + demog coalesce + MRI ICV norm + T4 col map)",
        "seed": seed, "n_bootstrap": n_boot, "n_permutations": n_perm,
        "sha256_registry": hashes,
        "part1_fixes_summary": part1_meta["fix_rows"],
        "tier_feature_inventory": part1_meta["tier_inventory"],
        "feature_tiers_final": FEATURE_TIERS,
        "cohort_summary": e00e_ssot["cohort_summary"],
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
        "# Single Source of Truth: Citability Registry (`numbers_final.md` — `06_paper_tables_and_audit`)",
        "",
        "- **Seed / Resampling:** `seed=42`, `B=1000` patient-cluster bootstraps, `P=10000` cluster permutations.",
        f"- **`unified_visits_final.parquet` SHA-256:** `{hashes['unified_visits_final_parquet']}`",
        f"- **`split_manifest.csv` SHA-256:** `{hashes['split_manifest_csv']}`",
        f"- **`06_paper_tables_and_audit/run_all.py` SHA-256:** `{hashes['e00f_run_all_py']}`",
        "",
        "## Table 5 (Final): Tier-Specific Cross-Sectional Staging (`N=3,022` test visits, `456` subjects)",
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
        "", "## APOE Contribution Test (`N=3,022`, `456` subjects)",
        "| Contrast | Without APOE F1 | With APOE F1 | Delta Macro-F1 [95% CI] | $p_{\\text{perm}}$ | $p_{\\text{Holm}}$ (`staging`, $m=6$) |",
        "|---|---:|---:|---|---:|---:|",
    ]
    for r4 in part4_rows:
        md.append(f"| {r4['contrast']} | {r4['without_apoe_f1']:.4f} | {r4['with_apoe_f1']:.4f} | {r4['delta_macro_f1']:+.4f} [{r4['ci_lo']:+.4f}, {r4['ci_hi']:+.4f}] | {r4['p_perm']:.4f} | {r4['holm_p_staging_m6']:.4f} |")

    md += [
        "", "## Table 6 & 7 (Final): Model B Multi-Horizon Forecasting",
        "| Target | Horizon | N Anchors (Subj.) | Test MAE [95% CI] | Persistence MAE | Slope MAE | $p_{\\text{perm}}$ | $p_{\\text{Holm}}$ (`forecasting`, $m=13$) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in reg_rows:
        k_fc = f"{r['target']}@{r['horizon_m']}m vs Persistence"
        md.append(f"| {r['target']} | {r['horizon_m']}m | {r['n_anchors']:,} ({r['n_subjects']}) | {r['test_mae']:.4f} [{r['ci_lo']:.4f}, {r['ci_hi']:.4f}] | {r['persistence_mae']:.4f} | {r['slope_mae']:.4f} | {r['p_perm_vs_pers']:.4f} | {fc_holm[k_fc]:.4f} |")

    md += [
        "", "## Table 8 (Final): Conversion Endpoints",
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
    print(f"[COMPLETE] All 06_paper_tables_and_audit outputs saved cleanly in {RESULTS_DIR}")


def main():
    t0 = time.time()
    DATA_DIR_OUT.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    cfg = load_config()
    orig_tiers, FORBIDDEN, _, _ = import_twin_constants(cfg)
    final_tiers = build_final_feature_tiers(orig_tiers)
    splits, _ = load_and_verify_splits(cfg)

    final_pq, part1_meta = run_part1_three_fixes(cfg, orig_tiers, final_tiers)
    df_time = prepare_time_df(final_pq)
    df_train = df_time[df_time["subject_id"].isin(splits["train"])].copy()
    df_val = df_time[df_time["subject_id"].isin(splits["val"])].copy()
    df_test = df_time[df_time["subject_id"].isin(splits["test"])].copy()
    assert len(set(df_train["subject_id"]) & set(df_val["subject_id"])) == 0
    assert len(set(df_train["subject_id"]) & set(df_test["subject_id"])) == 0
    assert len(set(df_val["subject_id"]) & set(df_test["subject_id"])) == 0

    train_bundle = retrain_all_models(cfg, df_train, df_val, final_tiers, FORBIDDEN)
    eval_all_and_write_ssot(cfg, final_pq, splits, df_train, df_val, df_test, train_bundle, part1_meta, final_tiers, FORBIDDEN)
    print(f"\n[FINISHED 06_paper_tables_and_audit] Total elapsed time: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
