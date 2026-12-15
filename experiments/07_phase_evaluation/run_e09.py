"""
experiments/07_phase_evaluation/run_e09.py
================================
Locked Phase-Based Enrollment-Cohort Confirmation Analysis (`07_phase_evaluation`).
Strictly executes pre-specified protocol in experiments/07_phase_evaluation/PRESPEC.md
(verified by SHA-256 against PRESPEC.sha256 before any data access).

- Development Set : ORIGPROT in {"ADNI1", "ADNIGO"}, split 85/15 by subject_id
                    (stratified on baseline_diagnosis, ever_converted; seed=42).
- Confirmation Set: ORIGPROT in {"ADNI2", "ADNI3"}, held out untouched until a
                    single final evaluation run after all models & val calibrators
                    are trained and saved.
- Excluded        : ADNI4 (reported separately if present) and Missing/Unmatched ORIGPROT.
- Note            : Enrollment-cohort holdout (not temporal holdout; rollover subjects
                    initialed in ADNI1/GO contribute later visits to Development).
- Sequence models : Excluded per PRESPEC.md.

NEVER modifies paper/, server/, master_latex/, 05_model_retraining/, or 06_paper_tables_and_audit/.
"""

from __future__ import annotations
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
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

E09_DIR = Path(__file__).resolve().parent
RESULTS_DIR = E09_DIR / "results"
LATEX_DIR = E09_DIR / "latex"
EXP_DIR = E09_DIR.parent
PRIVATE_DIR = EXP_DIR / "cached_predictions"
WEIGHTS_OUT = PRIVATE_DIR / "e09_weights"
E00F_DIR = EXP_DIR / "06_paper_tables_and_audit"
E00F_PARQUET = E00F_DIR / "data" / "unified_visits_final.parquet"
E00F_SSOT_JSON = E00F_DIR / "results" / "numbers_final.json"

sys.path.insert(0, str(EXP_DIR))

from common.loaders import (
    assert_zero_forbidden,
    get_time_axis_df,
    import_twin_constants,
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
from 06_paper_tables_and_audit.run_all import build_final_feature_tiers

LABEL_NAMES = ["CN", "MCI", "AD"]


def verify_prespec_hash() -> str:
    prespec_path = E09_DIR / "PRESPEC.md"
    hash_path = E09_DIR / "PRESPEC.sha256"
    assert prespec_path.exists() and hash_path.exists(), "PRESPEC.md or PRESPEC.sha256 missing!"
    expected = hash_path.read_text(encoding="ascii").strip().split()[0].lower()
    actual = sha256_file(prespec_path).lower()
    assert actual == expected, f"PRESPEC.md was modified! Expected {expected}, got {actual}"
    print(f"[PRESPEC VERIFIED] SHA-256 = {actual}")
    return actual


def fit_val_temperature(logits_val: np.ndarray, y_val: np.ndarray) -> float:
    def nll(T: float) -> float:
        p = np.clip(softmax(logits_val, temperature=T), 1e-7, 1.0)
        return -float(np.mean(np.log(p[np.arange(len(y_val)), y_val.astype(int)])))
    return float(minimize_scalar(nll, bounds=(0.1, 10.0), method="bounded").x)


def prepare_time_df(parquet_path: Path) -> pd.DataFrame:
    df = pd.read_parquet(parquet_path)
    if "MMSCORE" in df.columns:
        if "MMSE" in df.columns:
            df["MMSE"] = df["MMSCORE"].fillna(df["MMSE"])
        else:
            df["MMSE"] = df["MMSCORE"]
        df = df.drop(columns=["MMSCORE"])
    return get_time_axis_df(df)


def main():
    t0 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    LATEX_DIR.mkdir(parents=True, exist_ok=True)
    WEIGHTS_OUT.mkdir(parents=True, exist_ok=True)

    prespec_sha = verify_prespec_hash()
    assert E00F_PARQUET.exists() and E00F_SSOT_JSON.exists(), "Run 06_paper_tables_and_audit/run_all.py before 07_phase_evaluation!"

    cfg = load_config()
    seed = int(cfg["seed"])
    n_boot = int(cfg["n_bootstrap"])
    n_perm = int(cfg["n_permutations"])
    repo_root = Path(cfg["paths"]["repo_root"])

    orig_tiers, FORBIDDEN, _, _ = import_twin_constants(cfg)
    FEATURE_TIERS = build_final_feature_tiers(orig_tiers)

    # Load repaired E00f parquet & vitals (vitals used solely for modality availability table)
    df_raw_full = pd.read_parquet(E00F_PARQUET)
    df_time_full = prepare_time_df(E00F_PARQUET)
    v_clean = build_vitals_table(Path(cfg["paths"]["vitals_csv"]))
    df_time_full = merge_vitals_backward(df_time_full, v_clean)

    # Map ORIGPROT per subject_id strictly from ADNIMERGE_13Aug2025.csv
    adni_full = pd.read_csv(repo_root / "server/data/ADNIMERGE_13Aug2025.csv", low_memory=False, usecols=["PTID", "ORIGPROT"])
    prot_per_pt = adni_full.dropna(subset=["ORIGPROT"]).groupby("PTID")["ORIGPROT"].agg(lambda s: list(s.unique()))
    multi_prot = {pt: prots for pt, prots in prot_per_pt.items() if len(prots) > 1}
    assert len(multi_prot) == 0, f"Ambiguous ORIGPROT per participant: {list(multi_prot.items())[:5]}"
    subj_origprot = {pt: prots[0] for pt, prots in prot_per_pt.items()}

    all_sids = sorted(df_raw_full["subject_id"].unique())
    dev_prots = {"ADNI1", "ADNIGO"}
    conf_prots = {"ADNI2", "ADNI3"}

    # Assign cohort partitions by subject_id
    subj_records = []
    for sid in all_sids:
        op = subj_origprot.get(sid, "MISSING")
        if op in dev_prots:
            group = "Development"
        elif op in conf_prots:
            group = "Confirmation"
        elif op == "ADNI4":
            group = "Excluded_ADNI4"
        else:
            group = "Excluded_Missing_ORIGPROT"

        grp_t = df_time_full[df_time_full["subject_id"] == sid].sort_values("visit_month")
        grp_r = df_raw_full[df_raw_full["subject_id"] == sid]
        bl_dx = int(grp_t.iloc[0]["DIAGNOSIS"]) if len(grp_t) > 0 else -1
        dxs = grp_t["DIAGNOSIS"].dropna().astype(int).values
        ever_conv = int((len(dxs) > 0) and (dxs[0] < 3) and (3 in dxs[1:]))
        subj_records.append({
            "subject_id": sid, "ORIGPROT": op, "phase_group": group,
            "baseline_diagnosis": bl_dx, "ever_converted": ever_conv,
            "strat_key": f"{bl_dx}_{ever_conv}",
            "raw_visits": int(len(grp_r)), "filtered_visits": int(len(grp_t)),
        })
    subj_df = pd.DataFrame(subj_records)

    # Stratified 85/15 participant split on Development Set (seed=42)
    dev_sub_df = subj_df[(subj_df["phase_group"] == "Development") & (subj_df["filtered_visits"] > 0)].copy()
    # Handle ultra-rare strata safely for stratified split
    vc_strat = dev_sub_df["strat_key"].value_counts()
    strat_vec = dev_sub_df["strat_key"].where(dev_sub_df["strat_key"].map(vc_strat) >= 2, dev_sub_df["baseline_diagnosis"].astype(str))
    tr_sids_arr, va_sids_arr = train_test_split(
        dev_sub_df["subject_id"].astype(str).tolist(),
        test_size=0.15, random_state=seed, stratify=strat_vec.astype(str).tolist(),
    )
    dev_train_sids = set(tr_sids_arr)
    dev_val_sids = set(va_sids_arr)
    conf_sids = set(subj_df.loc[(subj_df["phase_group"] == "Confirmation") & (subj_df["filtered_visits"] > 0), "subject_id"])

    # Assert strict separation
    assert len(dev_train_sids & dev_val_sids) == 0, "LEAKAGE: dev_train / dev_val overlap!"
    assert len((dev_train_sids | dev_val_sids) & conf_sids) == 0, "LEAKAGE: Development / Confirmation overlap!"

    def assign_split(r):
        if r["subject_id"] in dev_train_sids:
            return "dev_train"
        if r["subject_id"] in dev_val_sids:
            return "dev_val"
        if r["subject_id"] in conf_sids:
            return "confirmation"
        return r["phase_group"]

    subj_df["subsplit"] = subj_df.apply(assign_split, axis=1)
    manifest_path = PRIVATE_DIR / "e09_phase_split_manifest.csv"
    subj_df[["subject_id", "ORIGPROT", "phase_group", "subsplit", "baseline_diagnosis", "ever_converted", "raw_visits", "filtered_visits"]].to_csv(manifest_path, index=False)
    manifest_sha = sha256_file(manifest_path)

    # 3(a) Accounting & Cohort Characteristics Tables (Development vs Confirmation vs Excluded)
    acc_rows = []
    for (grp, op, sub), gdf in subj_df.groupby(["phase_group", "ORIGPROT", "subsplit"]):
        acc_rows.append({
            "phase_group": grp, "ORIGPROT": op, "subsplit": sub,
            "n_participants": int(len(gdf)),
            "n_raw_rows": int(gdf["raw_visits"].sum()),
            "n_filtered_consultations": int(gdf["filtered_visits"].sum()),
        })
    pd.DataFrame(acc_rows).to_csv(RESULTS_DIR / "phase_split_accounting.csv", index=False)

    df_time_full["phase_group"] = df_time_full["subject_id"].map(subj_df.set_index("subject_id")["phase_group"])
    df_time_full["ORIGPROT_clean"] = df_time_full["subject_id"].map(subj_df.set_index("subject_id")["ORIGPROT"])

    t2b_cols = [c if c != "MMSCORE" else "MMSE" for c in FEATURE_TIERS["T2b"]]
    feat_cols = [f"feat_{c}" for c in t2b_cols]
    assert_zero_forbidden(feat_cols, FORBIDDEN, "E09 Model B & Conversion")

    cohort_rows = []
    shift_rows = []
    cohort_slices = [
        ("Development (ADNI1+GO)", df_time_full[df_time_full["phase_group"] == "Development"]),
        ("  - dev_train (85%)", df_time_full[df_time_full["subject_id"].isin(dev_train_sids)]),
        ("  - dev_val (15%)", df_time_full[df_time_full["subject_id"].isin(dev_val_sids)]),
        ("Confirmation (ADNI2+3)", df_time_full[df_time_full["phase_group"] == "Confirmation"]),
        ("  - ADNI2", df_time_full[df_time_full["ORIGPROT_clean"] == "ADNI2"]),
        ("  - ADNI3", df_time_full[df_time_full["ORIGPROT_clean"] == "ADNI3"]),
    ]
    if (subj_df["phase_group"] == "Excluded_ADNI4").any():
        cohort_slices.append(("Excluded ADNI4", df_time_full[df_time_full["phase_group"] == "Excluded_ADNI4"]))
    if (subj_df["phase_group"] == "Excluded_Missing_ORIGPROT").any():
        cohort_slices.append(("Excluded Missing ORIGPROT", df_time_full[df_time_full["phase_group"] == "Excluded_Missing_ORIGPROT"]))

    for lbl, sub_df in cohort_slices:
        n_v = len(sub_df)
        n_s = int(sub_df["subject_id"].nunique())
        cn_n = int((sub_df["DIAGNOSIS"] == 1).sum())
        mci_n = int((sub_df["DIAGNOSIS"] == 2).sum())
        ad_n = int((sub_df["DIAGNOSIS"] == 3).sum())

        # Event counts at 6/12/24m (Primary iii: MCI -> AD; Secondary ii: CN+MCI -> AD)
        ev_info = {}
        for h in cfg["horizons_months"]:
            ah = build_anchors_with_history(sub_df, h, t2b_cols, cfg["horizon_tolerance_months"])
            if ah.empty or "future_dx" not in ah.columns:
                ev_info[f"iii_{h}m_N"] = 0
                ev_info[f"iii_{h}m_ev"] = 0
                ev_info[f"iii_{h}m_subj"] = 0
                ev_info[f"ii_{h}m_N"] = 0
                ev_info[f"ii_{h}m_ev"] = 0
                ev_info[f"ii_{h}m_subj"] = 0
            else:
                ah["converted_ad"] = (ah["future_dx"] == 3).astype(int)
                mci_a = ah[ah["anchor_dx"] == 2].dropna(subset=["anchor_dx", "anchor_MMSE", "converted_ad"])
                all_a = ah[ah["anchor_dx"] < 3].dropna(subset=["anchor_dx", "anchor_MMSE", "converted_ad"])
                ev_info[f"iii_{h}m_N"] = len(mci_a)
                ev_info[f"iii_{h}m_ev"] = int(mci_a["converted_ad"].sum())
                ev_info[f"iii_{h}m_subj"] = int(mci_a["subject_id"].nunique())
                ev_info[f"ii_{h}m_N"] = len(all_a)
                ev_info[f"ii_{h}m_ev"] = int(all_a["converted_ad"].sum())
                ev_info[f"ii_{h}m_subj"] = int(all_a["subject_id"].nunique())

        # Participant baseline demographics for distribution shift
        bl_df = sub_df.sort_values("visit_month").groupby("subject_id", as_index=False).first()
        row_c = {
            "cohort_slice": lbl, "n_subjects": n_s, "n_consultations": n_v,
            "CN_n": cn_n, "CN_pct": round(cn_n / max(n_v, 1) * 100, 2),
            "MCI_n": mci_n, "MCI_pct": round(mci_n / max(n_v, 1) * 100, 2),
            "AD_n": ad_n, "AD_pct": round(ad_n / max(n_v, 1) * 100, 2),
            "cdr_pct": round(float(sub_df["CDGLOBAL"].notna().mean() * 100), 2),
            "mmse_pct": round(float(sub_df["MMSE"].notna().mean() * 100), 2),
            "adas11_pct": round(float(sub_df["TOTSCORE"].notna().mean() * 100), 2),
            "csf_pct": round(float(sub_df["ABETA"].notna().mean() * 100), 2),
            "mri_pct": round(float((sub_df["mri_obs"] == 1).mean() * 100), 2),
            "apoe_pct": round(float(sub_df["apoe4_count"].notna().mean() * 100), 2),
            "vitals_pct": round(float((sub_df["vitals_obs"] == 1).mean() * 100), 2),
        }
        row_c.update(ev_info)
        cohort_rows.append(row_c)

        shift_rows.append({
            "cohort_slice": lbl, "n_subjects": n_s, "n_consultations": n_v,
            "entry_age_mean_sd": f"{bl_df['entry_age'].mean():.2f} +/- {bl_df['entry_age'].std():.2f}",
            "female_pct": round(float((bl_df["sex"] == 1).mean() * 100), 2),
            "edu_years_mean_sd": f"{bl_df['education_years'].mean():.2f} +/- {bl_df['education_years'].std():.2f}",
            "apoe4_carrier_subj_pct": round(float((bl_df["apoe4_count"].dropna() > 0).mean() * 100), 2) if bl_df["apoe4_count"].notna().any() else np.nan,
            "bl_CN_pct": round(float((bl_df["DIAGNOSIS"] == 1).mean() * 100), 2),
            "bl_MCI_pct": round(float((bl_df["DIAGNOSIS"] == 2).mean() * 100), 2),
            "bl_AD_pct": round(float((bl_df["DIAGNOSIS"] == 3).mean() * 100), 2),
            "mmse_bl_mean_sd": f"{bl_df['MMSE'].mean():.2f} +/- {bl_df['MMSE'].std():.2f}",
            "csf_visit_pct": row_c["csf_pct"], "mri_visit_pct": row_c["mri_pct"],
            "apoe_visit_pct": row_c["apoe_pct"], "vitals_visit_pct": row_c["vitals_pct"],
        })

    pd.DataFrame(cohort_rows).to_csv(RESULTS_DIR / "phase_cohort_and_availability.csv", index=False)
    pd.DataFrame(shift_rows).to_csv(RESULTS_DIR / "phase_distribution_shift.csv", index=False)
    print(f"[3a] Phase accounting & availability tables saved. Dev={len(dev_train_sids)+len(dev_val_sids)} subj, Conf={len(conf_sids)} subj")

    # =========================================================================
    # 3(b) TRAIN ALL MODELS STRICTLY ON DEVELOPMENT (dev_train / dev_val)
    # Confirmation set is NEVER touched during this entire block!
    # =========================================================================
    print("\n[3b] Training all Development models (dev_train/dev_val ONLY) ...")
    df_tr = df_time_full[df_time_full["subject_id"].isin(dev_train_sids)].copy()
    df_va = df_time_full[df_time_full["subject_id"].isin(dev_val_sids)].copy()

    vc_tr = df_tr.groupby("subject_id")["visit_month"].count().rename("n_v")
    tr_w = df_tr.merge(vc_tr, on="subject_id", how="left")
    w_tr = (1.0 / tr_w["n_v"].clip(lower=1)).values
    y_tr = tr_w["DX_label"].values
    y_va = df_va["DX_label"].values

    def prep_X(df_in: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
        return pd.DataFrame({c: (df_in[c] if c in df_in.columns else np.nan) for c in cols}).astype(float)

    staging_models, staging_temps = {}, {}
    staging_tier_specs = [(t, [c if c != "MMSCORE" else "MMSE" for c in FEATURE_TIERS[t]]) for t in ["T1", "T1b", "T2a", "T2b", "T3", "T4"]]
    t1_noapoe = [c for c in [c if c != "MMSCORE" else "MMSE" for c in FEATURE_TIERS["T1"]] if c != "apoe4_count"]
    staging_tier_specs.append(("T1_noAPOE", t1_noapoe))

    for tname, cols in staging_tier_specs:
        assert_zero_forbidden(cols, FORBIDDEN, f"E09 staging {tname}")
        clf = CatBoostClassifier(
            iterations=600, depth=6, learning_rate=0.05,
            loss_function="MultiClass", eval_metric="Accuracy",
            class_weights=[1.0, 1.5, 2.0], random_seed=seed,
            verbose=0, early_stopping_rounds=50, use_best_model=True,
        )
        clf.fit(Pool(prep_X(tr_w, cols), label=y_tr, weight=w_tr),
                eval_set=Pool(prep_X(df_va, cols), label=y_va), verbose=False)
        clf.save_model(str(WEIGHTS_OUT / f"e09_stager_{tname}.cbm"))
        T_val = fit_val_temperature(clf.predict(prep_X(df_va, cols), prediction_type="RawFormulaVal"), y_va)
        staging_models[tname], staging_temps[tname] = clf, T_val
        print(f"  Dev Staging {tname:<10} | trees={clf.tree_count_:3d} | dev_val T={T_val:.4f}")

    # Development Model B, Val Mondrian Quantiles, Conversion (iii, ii) & Logistic Baselines
    reg_models, reg_qmaps, conv_models, base_logregs = {}, {}, {}, {}
    for h in cfg["horizons_months"]:
        anc_tr = build_anchors_with_history(df_tr, h, t2b_cols, cfg["horizon_tolerance_months"])
        anc_va = build_anchors_with_history(df_va, h, t2b_cols, cfg["horizon_tolerance_months"])

        for target in ["MMSE", "CDGLOBAL", "TOTSCORE"]:
            tr_v = anc_tr.dropna(subset=[f"future_{target}"])
            va_v = anc_va.dropna(subset=[f"future_{target}"])
            reg = CatBoostRegressor(
                iterations=400, depth=5, learning_rate=0.05,
                loss_function="MAE", random_seed=seed, verbose=0, early_stopping_rounds=40,
            )
            reg.fit(tr_v[feat_cols].astype(float), tr_v[f"future_{target}"].values,
                    eval_set=(va_v[feat_cols].astype(float), va_v[f"future_{target}"].values), verbose=False)
            reg.save_model(str(WEIGHTS_OUT / f"e09_reg_{target}_{h}m.cbm"))
            reg_models[(target, h)] = reg

            # Stage-conditional Mondrian 90% conformal quantiles fitted strictly on dev_val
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
            reg_qmaps[(target, h)] = q_map

        for anc_d in (anc_tr, anc_va):
            anc_d["converted_ad"] = (anc_d["future_dx"] == 3).astype(int)

        for cname, mtr, mva in [
            ("iii_AD_only_MCI_only", anc_tr["anchor_dx"] == 2, anc_va["anchor_dx"] == 2),
            ("ii_AD_only_CN_MCI", anc_tr["anchor_dx"] < 3, anc_va["anchor_dx"] < 3),
        ]:
            tr_c = anc_tr[mtr].dropna(subset=["anchor_dx", "anchor_MMSE", "converted_ad"])
            va_c = anc_va[mva].dropna(subset=["anchor_dx", "anchor_MMSE", "converted_ad"])
            clf_c = CatBoostClassifier(
                iterations=400, depth=5, learning_rate=0.05,
                loss_function="Logloss", random_seed=seed, verbose=0, early_stopping_rounds=40,
            )
            clf_c.fit(tr_c[feat_cols].astype(float), tr_c["converted_ad"].astype(int),
                      eval_set=(va_c[feat_cols].astype(float), va_c["converted_ad"].astype(int)), verbose=False)
            clf_c.save_model(str(WEIGHTS_OUT / f"e09_conv_{cname}_{h}m.cbm"))
            conv_models[(cname, h)] = clf_c

            lr_sm = LogisticRegression(random_state=seed).fit(tr_c[["anchor_dx", "anchor_MMSE"]], tr_c["converted_ad"].astype(int))
            if tr_c["anchor_dx"].nunique() > 1:
                lr_so = LogisticRegression(random_state=seed).fit(tr_c[["anchor_dx"]], tr_c["converted_ad"].astype(int))
                base_logregs[(cname, h)] = (lr_sm, lr_so, float(tr_c["converted_ad"].mean()))
            else:
                base_logregs[(cname, h)] = (lr_sm, None, float(tr_c["converted_ad"].mean()))

    print("  All Development models & validation calibrators finalized and saved.")

    # =========================================================================
    # 3(c) SINGLE-SHOT EVALUATION ON FROZEN CONFIRMATION SET (ADNI2 + ADNI3)
    # =========================================================================
    print("\n[3c] Executing SINGLE-SHOT evaluation on held-out Confirmation Set (ADNI2+3) ...")
    df_conf = df_time_full[df_time_full["subject_id"].isin(conf_sids)].copy().reset_index(drop=True)
    y_co = df_conf["DX_label"].values
    s_co = df_conf["subject_id"].values
    n_co, n_sub_co = len(df_conf), int(df_conf["subject_id"].nunique())

    # Staging table
    e09_staging_rows = []
    tier_preds_conf = {}
    for tname, _ in staging_tier_specs:
        clf_t, T_t = staging_models[tname], staging_temps[tname]
        f_t = list(clf_t.feature_names_)
        probs_t = softmax(clf_t.predict(prep_X(df_conf, f_t), prediction_type="RawFormulaVal"), T_t)
        preds_t = probs_t.argmax(axis=1)
        tier_preds_conf[tname] = preds_t

        acc = float(accuracy_score(y_co, preds_t))
        bacc = float(balanced_accuracy_score(y_co, preds_t))
        mf1, lo, hi = cluster_bootstrap_macro_f1_fast(s_co, y_co, preds_t, n_boot=n_boot, seed=seed)
        ece = compute_multiclass_ece(probs_t, y_co, n_bins=cfg["n_ece_bins"])
        cm = confusion_matrix(y_co, preds_t, labels=[0, 1, 2])
        cr = classification_report(y_co, preds_t, labels=[0, 1, 2], target_names=LABEL_NAMES, zero_division=0, output_dict=True)

        e09_staging_rows.append({
            "tier": tname, "n_features": len(f_t), "dev_val_temperature": round(T_t, 4),
            "n_visits": n_co, "n_subjects": n_sub_co, "is_descriptive": bool(n_sub_co < 50),
            "acc": round(acc, 4), "bal_acc": round(bacc, 4),
            "macro_f1": round(mf1, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
            "rec_CN": round(float(cr["CN"]["recall"]), 4), "rec_MCI": round(float(cr["MCI"]["recall"]), 4), "rec_AD": round(float(cr["AD"]["recall"]), 4),
            "ece": round(ece, 4),
            "cm_CN_CN": int(cm[0, 0]), "cm_CN_MCI": int(cm[0, 1]), "cm_CN_AD": int(cm[0, 2]),
            "cm_MCI_CN": int(cm[1, 0]), "cm_MCI_MCI": int(cm[1, 1]), "cm_MCI_AD": int(cm[1, 2]),
            "cm_AD_CN": int(cm[2, 0]), "cm_AD_MCI": int(cm[2, 1]), "cm_AD_AD": int(cm[2, 2]),
        })
        print(f"  Conf Staging {tname:<9} | F1={mf1:.4f} [{lo:.4f},{hi:.4f}] | Acc={acc:.4f} | ECE={ece:.4f}")
    pd.DataFrame(e09_staging_rows).to_csv(RESULTS_DIR / "e09_staging.csv", index=False)

    # C4: Modality Contrasts on Confirmation Set (tier-specific models, no significance threshold)
    c4_rows = []
    for clbl, sub_mask, ta, tb in [
        ("CSF (T3 vs T2b) [ABETA non-null]", df_conf["ABETA"].notna().values, "T2b", "T3"),
        ("MRI (T4 vs T2b) [mri_obs==1]", (df_conf["mri_obs"] == 1).values, "T2b", "T4"),
        ("APOE (T1 vs T1_noAPOE) [all visits]", np.ones(len(df_conf), dtype=bool), "T1_noAPOE", "T1"),
    ]:
        s_sub = s_co[sub_mask]
        y_sub = y_co[sub_mask]
        pa_sub = tier_preds_conf[ta][sub_mask]
        pb_sub = tier_preds_conf[tb][sub_mask]
        n_s_c4 = int(pd.Series(s_sub).nunique())
        f1_a = float(f1_score(y_sub, pa_sub, average="macro", zero_division=0))
        f1_b = float(f1_score(y_sub, pb_sub, average="macro", zero_division=0))
        d_c4, lo_c4, hi_c4, p_c4 = cluster_swap_perm_macro_f1_p(s_sub, y_sub, pa_sub, pb_sub, n_perm=n_perm, seed=seed)
        c4_rows.append({
            "contrast": clbl, "n_visits": int(sub_mask.sum()), "n_subjects": n_s_c4,
            "is_descriptive_lt100_subj": bool(n_s_c4 < 100),
            "base_f1": round(f1_a, 4), "plus_mod_f1": round(f1_b, 4),
            "delta_macro_f1": round(d_c4, 4), "ci_lo": round(lo_c4, 4), "ci_hi": round(hi_c4, 4),
            "p_perm": round(p_c4, 5),
        })
        print(f"  Conf C4 {clbl} | N={int(sub_mask.sum())} ({n_s_c4} subj) | delta={d_c4:+.4f} (p={p_c4:.4f})")
    pd.DataFrame(c4_rows).to_csv(RESULTS_DIR / "e09_modality_contrasts_c4.csv", index=False)

    # Forecasting, Conformal Coverage, & Conversion on Confirmation Set
    fc_rows, cov_rows, conv_rows = [], [], []
    conf_m8_items = []  # Exact 8 contrasts: 4 C2 + 4 C3

    for h in cfg["horizons_months"]:
        anc_co = build_anchors_with_history(df_conf, h, t2b_cols, cfg["horizon_tolerance_months"])

        for target in ["MMSE", "CDGLOBAL", "TOTSCORE"]:
            reg = reg_models[(target, h)]
            q_map = reg_qmaps[(target, h)]
            co_v = anc_co.dropna(subset=[f"future_{target}", f"anchor_{target}"]).reset_index(drop=True)
            n_subj_v = int(co_v["subject_id"].nunique())
            y_v = co_v[f"future_{target}"].values.astype(float)
            pers_v = co_v[f"anchor_{target}"].values.astype(float)
            slp_v = co_v[f"slope_{target}"].values.astype(float)
            s_v = co_v["subject_id"].values
            pred_v = reg.predict(co_v[feat_cols].astype(float))
            err_m, err_p = np.abs(y_v - pred_v), np.abs(y_v - pers_v)

            mae_m, lo_m, hi_m = cluster_bootstrap_mae_fast(s_v, err_m, n_boot=n_boot, seed=seed)
            res_p = paired_cluster_bootstrap_and_perm(
                s_v, lambda idx: float(np.mean(err_m[idx]) - np.mean(err_p[idx])),
                row_loss_a=err_p, row_loss_b=err_m, n_boot=n_boot, n_perm=n_perm, seed=seed,
            )
            is_c2 = (target in {"MMSE", "TOTSCORE"}) and (h in {12, 24})
            fc_rows.append({
                "target": target, "horizon_m": h, "in_confirmatory_m8": bool(is_c2),
                "n_anchors": len(co_v), "n_subjects": n_subj_v, "is_descriptive": bool(n_subj_v < 50),
                "conf_mae": round(mae_m, 4), "ci_lo": round(lo_m, 4), "ci_hi": round(hi_m, 4),
                "persistence_mae": round(float(np.mean(err_p)), 4),
                "slope_mae": round(float(np.mean(np.abs(y_v - slp_v))), 4),
                "delta_vs_pers": round(res_p["delta"], 4), "delta_ci_lo": round(res_p["ci_lo"], 4),
                "delta_ci_hi": round(res_p["ci_hi"], 4), "p_perm_vs_pers": round(res_p["p_perm"], 5),
                "holm_p_conf_m8": np.nan,
            })
            if is_c2:
                conf_m8_items.append({
                    "claim": "C2", "contrast": f"{target}@{h}m vs Persistence",
                    "direction_rule": "delta < 0", "n_units": len(co_v), "n_events": len(co_v), "n_subjects": n_subj_v,
                    "delta": res_p["delta"], "ci_lo": res_p["ci_lo"], "ci_hi": res_p["ci_hi"], "p_perm": res_p["p_perm"],
                    "dir_ok": bool(res_p["delta"] < 0), "min_sample_ok": bool(n_subj_v >= 50),
                })

            hw = np.array([q_map[int(d)] for d in co_v["anchor_dx"].values])
            cov_flags = (err_m <= hw).astype(float)
            cpt, clo, chi = cluster_bootstrap_ci(s_v, lambda idx: float(np.mean(cov_flags[idx])), n_boot=n_boot, seed=seed)
            cov_rows.append({
                "target": target, "horizon_m": h, "n_anchors": len(co_v), "n_subjects": n_subj_v,
                "coverage_pct": round(cpt * 100, 2), "ci_lo_pct": round(clo * 100, 2), "ci_hi_pct": round(chi * 100, 2),
                "median_half_width": round(float(np.median(hw)), 4),
            })

        anc_co["converted_ad"] = (anc_co["future_dx"] == 3).astype(int)
        for cname, role_lbl, mco in [
            ("iii_AD_only_MCI_only", "Primary: AD-only (MCI)", anc_co["anchor_dx"] == 2),
            ("ii_AD_only_CN_MCI", "Secondary: AD-only (CN+MCI)", anc_co["anchor_dx"] < 3),
        ]:
            co_c = anc_co[mco].dropna(subset=["anchor_dx", "anchor_MMSE", "converted_ad"]).reset_index(drop=True)
            yc = co_c["converted_ad"].values.astype(int)
            sc = co_c["subject_id"].values
            n_ev_c = int(yc.sum())
            n_sub_c = int(co_c["subject_id"].nunique())
            is_desc = bool((n_ev_c < 30) or (n_sub_c < 50))

            clf_c = conv_models[(cname, h)]
            probs_c = clf_c.predict_proba(co_c[feat_cols].astype(float))[:, 1]
            auc_pt, auc_lo, auc_hi = cluster_bootstrap_ci(
                sc, lambda idx: float(fast_auroc(yc[idx], probs_c[idx])), n_boot=n_boot, seed=seed, min_classes_arr=yc,
            )
            cal_c = compute_binary_calibration(yc, probs_c, n_bins=5)

            lr_sm, lr_so, tr_rate = base_logregs[(cname, h)]
            p_sm = lr_sm.predict_proba(co_c[["anchor_dx", "anchor_MMSE"]])[:, 1]
            p_so = lr_so.predict_proba(co_c[["anchor_dx"]])[:, 1] if lr_so is not None else np.full(len(co_c), tr_rate)
            r_sm = paired_cluster_auroc_diff(sc, yc, p_sm, probs_c, n_boot=n_boot, n_perm=n_perm, seed=seed)
            r_so = paired_cluster_auroc_diff(sc, yc, p_so, probs_c, n_boot=n_boot, n_perm=n_perm, seed=seed)

            is_c3 = (cname == "iii_AD_only_MCI_only") and (h in {12, 24})
            conv_rows.append({
                "definition": cname, "role": role_lbl, "horizon_m": h, "in_confirmatory_m8": bool(is_c3),
                "n_anchors": len(co_c), "n_events": n_ev_c, "n_subjects": n_sub_c,
                "is_descriptive": is_desc, "event_rate_pct": round(float(yc.mean() * 100), 2),
                "auroc": round(auc_pt, 4), "ci_lo": round(auc_lo, 4), "ci_hi": round(auc_hi, 4),
                "pr_auc": round(compute_pr_auc(yc, probs_c), 4),
                "brier": round(cal_c["brier"], 4), "bss": round(cal_c["bss"], 4), "ece": round(cal_c["ece"], 4),
                "stage_mmse_auroc": round(fast_auroc(yc, p_sm), 4),
                "delta_vs_stage_mmse": round(r_sm["delta"], 4), "p_perm_vs_stage_mmse": round(r_sm["p_perm"], 5),
                "holm_p_vs_stage_mmse": np.nan,
                "stage_only_auroc": round(fast_auroc(yc, p_so), 4),
                "delta_vs_stage_only": round(r_so["delta"], 4), "p_perm_vs_stage_only": round(r_so["p_perm"], 5),
                "holm_p_vs_stage_only": np.nan,
            })
            if is_c3:
                for blbl, r_b in [("Stage+MMSE_LogReg", r_sm), ("Stage_only_LogReg", r_so)]:
                    conf_m8_items.append({
                        "claim": "C3", "contrast": f"Primary AD-only (MCI) @{h}m vs {blbl}",
                        "direction_rule": "delta > 0", "n_units": len(co_c), "n_events": n_ev_c, "n_subjects": n_sub_c,
                        "delta": r_b["delta"], "ci_lo": r_b["ci_lo"], "ci_hi": r_b["ci_hi"], "p_perm": r_b["p_perm"],
                        "dir_ok": bool(r_b["delta"] > 0), "min_sample_ok": bool((n_ev_c >= 30) and (n_sub_c >= 50)),
                    })

    # Apply Holm across the EXACT m=8 confirmation family (4 C2 + 4 C3)
    assert len(conf_m8_items) == 8, f"Expected 8 confirmatory contrasts, got {len(conf_m8_items)}"
    hps_m8 = holm_bonferroni([x["p_perm"] for x in conf_m8_items])
    holm_m8_map = {}
    for it, hp in zip(conf_m8_items, hps_m8):
        it["holm_p"] = round(float(hp), 5)
        it["replicates"] = bool(it["dir_ok"] and (hp < 0.05) and it["min_sample_ok"])
        holm_m8_map[it["contrast"]] = it

    for r in fc_rows:
        if r["in_confirmatory_m8"]:
            r["holm_p_conf_m8"] = holm_m8_map[f"{r['target']}@{r['horizon_m']}m vs Persistence"]["holm_p"]
    for r in conv_rows:
        if r["in_confirmatory_m8"]:
            r["holm_p_vs_stage_mmse"] = holm_m8_map[f"Primary AD-only (MCI) @{r['horizon_m']}m vs Stage+MMSE_LogReg"]["holm_p"]
            r["holm_p_vs_stage_only"] = holm_m8_map[f"Primary AD-only (MCI) @{r['horizon_m']}m vs Stage_only_LogReg"]["holm_p"]

    pd.DataFrame(fc_rows).to_csv(RESULTS_DIR / "e09_forecasting.csv", index=False)
    pd.DataFrame(cov_rows).to_csv(RESULTS_DIR / "e09_conformal_coverage.csv", index=False)
    pd.DataFrame(conv_rows).to_csv(RESULTS_DIR / "e09_conversion.csv", index=False)
    pd.DataFrame(conf_m8_items).to_csv(RESULTS_DIR / "e09_confirmation_holm_m8.csv", index=False)

    # =========================================================================
    # 3(d) REPLICATION TABLE (Comparing vs locked E00f held-out test CIs)
    # =========================================================================
    e00f_ssot = json.load(open(E00F_SSOT_JSON, "r", encoding="utf-8"))
    orig_st_map = {r["tier"]: r for r in e00f_ssot["model_a_tier_specific_test"]}
    orig_fc_map = {(r["target"], r["horizon_m"]): r for r in e00f_ssot["model_b_regression_test"]}
    orig_cv_map = {(r["definition"], r["horizon_m"]): r for r in e00f_ssot["conversion_paired_baselines"]}
    orig_c4_map = {r["contrast"]: r for r in e00f_ssot["multiplicity_and_consistency"] if r["family"] == "staging"}

    conf_st_map = {r["tier"]: r for r in e09_staging_rows}
    conf_fc_map = {(r["target"], r["horizon_m"]): r for r in fc_rows}
    conf_cv_map = {(r["definition"], r["horizon_m"]): r for r in conv_rows}

    rep_rows = []
    # C1: T2b, T4 Macro-F1 CI overlap + ECE <= 0.05 at T2b, T3, T4
    for tier in ["T2b", "T4"]:
        eo, ec = orig_st_map[tier], conf_st_map[tier]
        ci_overlap = (ec["ci_lo"] <= eo["ci_hi"]) and (eo["ci_lo"] <= ec["ci_hi"])
        ece_ok = (conf_st_map["T2b"]["ece"] <= 0.05) and (conf_st_map["T3"]["ece"] <= 0.05) and (conf_st_map["T4"]["ece"] <= 0.05)
        rep_rows.append({
            "claim_id": f"C1_{tier}", "description": f"Staging {tier} Macro-F1 (CI overlap) & ECE<=0.05 (T2b..T4)",
            "orig_e00f_val": f"{eo['tier_specific_macro_f1']:.4f} [{eo['ci_lo']:.4f}, {eo['ci_hi']:.4f}] (ECE={eo['tier_specific_ece']:.4f})",
            "conf_e09_val": f"{ec['macro_f1']:.4f} [{ec['ci_lo']:.4f}, {ec['ci_hi']:.4f}] (ECE={ec['ece']:.4f})",
            "n_conf_units_subj": f"{ec['n_visits']:,} ({ec['n_subjects']})",
            "holm_p_m8": "N/A (no threshold)",
            "replicates": "Yes" if (ci_overlap and (ec["ece"] <= 0.05) and (ec["n_subjects"] >= 50)) else "No",
            "flags": f"CI_overlap={ci_overlap}; ECE_T2b/T3/T4={conf_st_map['T2b']['ece']:.4f}/{conf_st_map['T3']['ece']:.4f}/{conf_st_map['T4']['ece']:.4f}" + ("; DESCRIPTIVE" if ec["n_subjects"] < 50 else ""),
        })
    # Also check T3 ECE <= 0.05 explicitly inside C1 summary
    rep_rows.append({
        "claim_id": "C1_ECE_T3", "description": "Staging T3 calibration ECE <= 0.05",
        "orig_e00f_val": f"ECE={orig_st_map['T3']['tier_specific_ece']:.4f}",
        "conf_e09_val": f"ECE={conf_st_map['T3']['ece']:.4f} (F1={conf_st_map['T3']['macro_f1']:.4f} [{conf_st_map['T3']['ci_lo']:.4f}, {conf_st_map['T3']['ci_hi']:.4f}])",
        "n_conf_units_subj": f"{conf_st_map['T3']['n_visits']:,} ({conf_st_map['T3']['n_subjects']})",
        "holm_p_m8": "N/A (no threshold)",
        "replicates": "Yes" if conf_st_map["T3"]["ece"] <= 0.05 else "No",
        "flags": "Part of C1 ECE<=0.05 at T2b and above",
    })

    # C2: 4 Forecasting contrasts
    for tgt, hm in [("MMSE", 12), ("MMSE", 24), ("TOTSCORE", 12), ("TOTSCORE", 24)]:
        eo, ec = orig_fc_map[(tgt, hm)], conf_fc_map[(tgt, hm)]
        hm_it = holm_m8_map[f"{tgt}@{hm}m vs Persistence"]
        rep_rows.append({
            "claim_id": f"C2_{tgt}_{hm}m", "description": f"Forecast {tgt} @ {hm}m beats Persistence (delta MAE < 0)",
            "orig_e00f_val": f"MAE {eo['test_mae']:.4f} (delta={eo['delta_vs_pers']:+.4f} [{eo['delta_vs_pers_lo']:+.4f}, {eo['delta_vs_pers_hi']:+.4f}])",
            "conf_e09_val": f"MAE {ec['conf_mae']:.4f} (delta={ec['delta_vs_pers']:+.4f} [{ec['delta_ci_lo']:+.4f}, {ec['delta_ci_hi']:+.4f}])",
            "n_conf_units_subj": f"{ec['n_anchors']:,} ({ec['n_subjects']})",
            "holm_p_m8": f"{hm_it['holm_p']:.5f} (raw={hm_it['p_perm']:.5f})",
            "replicates": "Yes" if hm_it["replicates"] else "No",
            "flags": "DESCRIPTIVE (<50 subj)" if not hm_it["min_sample_ok"] else "Pass",
        })

    # C3: 4 Conversion contrasts (Primary AD-only MCI 12m, 24m vs Stage+MMSE & Stage_only)
    orig_base_lookup = {}
    for x in e00f_ssot["conversion_paired_baselines"]:
        orig_base_lookup[(x["definition"], x["horizon_m"], x["baseline"])] = x

    for hm in [12, 24]:
        ec = conf_cv_map[("iii_AD_only_MCI_only", hm)]
        for blbl, dcol, pcol, hcol in [
            ("Stage+MMSE_LogReg", "delta_vs_stage_mmse", "p_perm_vs_stage_mmse", "holm_p_vs_stage_mmse"),
            ("Stage_only_LogReg", "delta_vs_stage_only", "p_perm_vs_stage_only", "holm_p_vs_stage_only"),
        ]:
            ob = orig_base_lookup[("iii_AD_only_MCI_only", hm, blbl)]
            hm_it = holm_m8_map[f"Primary AD-only (MCI) @{hm}m vs {blbl}"]
            rep_rows.append({
                "claim_id": f"C3_MCI_{hm}m_{blbl}", "description": f"Primary AD-only (MCI) @{hm}m AUROC vs {blbl}",
                "orig_e00f_val": f"AUROC {ob['model_auroc']:.4f} (delta={ob['delta_auroc']:+.4f} [{ob['ci_lo']:+.4f}, {ob['ci_hi']:+.4f}])",
                "conf_e09_val": f"AUROC {ec['auroc']:.4f} (delta={ec[dcol]:+.4f} [{hm_it['ci_lo']:+.4f}, {hm_it['ci_hi']:+.4f}])",
                "n_conf_units_subj": f"{ec['n_anchors']:,} (ev={ec['n_events']}, {ec['n_subjects']})",
                "holm_p_m8": f"{ec[hcol]:.5f} (raw={ec[pcol]:.5f})",
                "replicates": "Yes" if hm_it["replicates"] else "No",
                "flags": "DESCRIPTIVE (<30 ev or <50 subj)" if ec["is_descriptive"] else "Pass",
            })

    # C4: Modality contrasts (no threshold; descriptive if <100 subj)
    c4_orig_keys = {
        "CSF (T3 vs T2b) [ABETA non-null]": "Staging: CSF (T3 vs T2b) [ABETA non-null]",
        "MRI (T4 vs T2b) [mri_obs==1]": "Staging: Multimodal (T4 vs T2b) [mri_obs==1]",
        "APOE (T1 vs T1_noAPOE) [all visits]": "Staging: APOE in T1 (T1 vs T1_noAPOE)",
    }
    for r4 in c4_rows:
        oc = orig_c4_map[c4_orig_keys[r4["contrast"]]]
        rep_rows.append({
            "claim_id": f"C4_{r4['contrast'].split()[0]}", "description": r4["contrast"] + " [No threshold]",
            "orig_e00f_val": f"delta={oc['delta']:+.4f} [{oc['ci_lo']:+.4f}, {oc['ci_hi']:+.4f}] (p={oc['p_perm']:.4f})",
            "conf_e09_val": f"delta={r4['delta_macro_f1']:+.4f} [{r4['ci_lo']:+.4f}, {r4['ci_hi']:+.4f}] (p={r4['p_perm']:.4f})",
            "n_conf_units_subj": f"{r4['n_visits']:,} ({r4['n_subjects']})",
            "holm_p_m8": "N/A (no threshold)",
            "replicates": "Descriptive only",
            "flags": "DESCRIPTIVE (<100 subj)" if r4["is_descriptive_lt100_subj"] else "Pass (>=100 subj); same direction" if (r4["delta_macro_f1"] > 0) else "Opposite/null direction",
        })

    pd.DataFrame(rep_rows).to_csv(RESULTS_DIR / "e09_replication_summary.csv", index=False)

    # =========================================================================
    # 3(f) WRITE RESULTS_E09.md & LATEX SNIPPET TABLE
    # =========================================================================
    md = [
        "# Enrollment-Cohort Confirmation Results (`07_phase_evaluation`)",
        "",
        f"- **Locked Protocol:** `experiments/07_phase_evaluation/PRESPEC.md` (`SHA-256 = {prespec_sha}`)",
        f"- **Repaired Data:** `experiments/06_paper_tables_and_audit/data/unified_visits_final.parquet` (`SHA-256 = {sha256_file(E00F_PARQUET)}`)",
        f"- **Private Phase Split Manifest:** `experiments/cached_predictions/e09_phase_split_manifest.csv` (`SHA-256 = {manifest_sha}`)",
        "- **Design Note:** Development (`ADNI1` + `ADNIGO`) vs. Confirmation (`ADNI2` + `ADNI3`) is an **enrollment-cohort holdout**, not a pure calendar/temporal holdout, because rollover participants initially enrolled in ADNI1/GO contribute their later follow-up visits to Development. Zero participant overlap asserted. Sequence models are excluded per `PRESPEC.md`.",
        "",
        "## 1. Phase Split & Event Counts",
        "| Cohort Slice | Subjects | Consultations | CN / MCI / AD (%) | CSF (%) | MRI (%) | APOE (%) | Primary (iii) 12m N (ev) | Primary (iii) 24m N (ev) |",
        "|---|---:|---:|---|---:|---:|---:|---|---|",
    ]
    for r in cohort_rows:
        md.append(
            f"| {r['cohort_slice']} | {r['n_subjects']:,} | {r['n_consultations']:,} | "
            f"{r['CN_pct']:.1f}% / {r['MCI_pct']:.1f}% / {r['AD_pct']:.1f}% | {r['csf_pct']:.1f}% | {r['mri_pct']:.1f}% | {r['apoe_pct']:.1f}% | "
            f"{r['iii_12m_N']:,} ({r['iii_12m_ev']}) | {r['iii_24m_N']:,} ({r['iii_24m_ev']}) |"
        )

    md += [
        "", "## 2. Confirmation Staging (`T1`–`T4`, `ADNI2`+`ADNI3` Single-Shot Test)",
        "| Tier | Feats | Dev-Val $T$ | N Visits (Subj.) | Acc | BalAcc | Macro-F1 [95% CI] | Recalls (CN/MCI/AD) | ECE |",
        "|---|---:|---:|---|---:|---:|---|---|---:|",
    ]
    for r in e09_staging_rows:
        md.append(f"| {r['tier']} | {r['n_features']} | {r['dev_val_temperature']:.4f} | {r['n_visits']:,} ({r['n_subjects']}) | {r['acc']:.4f} | {r['bal_acc']:.4f} | {r['macro_f1']:.4f} [{r['ci_lo']:.4f}, {r['ci_hi']:.4f}] | {r['rec_CN']:.3f}/{r['rec_MCI']:.3f}/{r['rec_AD']:.3f} | {r['ece']:.4f} |")

    md += [
        "", "## 3. Confirmation Forecasting (`Model B` vs Persistence & Slope; $p_{\\text{Holm}}$ in `confirmation`, $m=8$)",
        "| Target | Horizon | N (Subj.) | Conf MAE [95% CI] | Pers MAE | Slope MAE | $\\Delta$ vs Pers [95% CI] | $p_{\\text{perm}}$ | $p_{\\text{Holm}}$ ($m=8$) | 90% Mondrian Cov (%) |",
        "|---|---:|---|---:|---:|---:|---|---:|---:|---:|",
    ]
    cov_lk = {(c["target"], c["horizon_m"]): c["coverage_pct"] for c in cov_rows}
    for r in fc_rows:
        hp_s = f"{r['holm_p_conf_m8']:.5f}" if not pd.isna(r["holm_p_conf_m8"]) else "—"
        md.append(f"| {r['target']} | {r['horizon_m']}m | {r['n_anchors']:,} ({r['n_subjects']}) | {r['conf_mae']:.4f} [{r['ci_lo']:.4f}, {r['ci_hi']:.4f}] | {r['persistence_mae']:.4f} | {r['slope_mae']:.4f} | {r['delta_vs_pers']:+.4f} [{r['delta_ci_lo']:+.4f}, {r['delta_ci_hi']:+.4f}] | {r['p_perm_vs_pers']:.5f} | {hp_s} | {cov_lk[(r['target'], r['horizon_m'])]:.2f}% |")

    md += [
        "", "## 4. Confirmation Conversion (`Primary` & `Secondary`; $p_{\\text{Holm}}$ for `C3` in `confirmation`, $m=8$)",
        "| Role | Horizon | N (Ev., Subj.) | AUROC [95% CI] | PR-AUC | BSS | ECE | $\\Delta$ vs Stage+MMSE ($p_{\\text{Holm}}$) | $\\Delta$ vs Stage-only ($p_{\\text{Holm}}$) | Flag |",
        "|---|---:|---|---:|---:|---:|---:|---|---|---|",
    ]
    for r in conv_rows:
        hsm = f"{r['holm_p_vs_stage_mmse']:.5f}" if not pd.isna(r["holm_p_vs_stage_mmse"]) else f"raw {r['p_perm_vs_stage_mmse']:.5f}"
        hso = f"{r['holm_p_vs_stage_only']:.5f}" if not pd.isna(r["holm_p_vs_stage_only"]) else f"raw {r['p_perm_vs_stage_only']:.5f}"
        flg = "DESCRIPTIVE" if r["is_descriptive"] else "Pass"
        md.append(f"| {r['role']} | {r['horizon_m']}m | {r['n_anchors']:,} ({r['n_events']}, {r['n_subjects']}) | {r['auroc']:.4f} [{r['ci_lo']:.4f}, {r['ci_hi']:.4f}] | {r['pr_auc']:.4f} | {r['bss']:+.4f} | {r['ece']:.4f} | {r['delta_vs_stage_mmse']:+.4f} ({hsm}) | {r['delta_vs_stage_only']:+.4f} ({hso}) | {flg} |")

    md += [
        "", "## 5. Pre-Specified Replication Summary (`PRESPEC.md` Claims C1–C4)",
        "| Claim ID | Description | E00f Main Test | E09 Confirmation | $p_{\\text{Holm}}$ ($m=8$) | Replicates? | Flags |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rep_rows:
        md.append(f"| {r['claim_id']} | {r['description']} | {r['orig_e00f_val']} | {r['conf_e09_val']} | {r['holm_p_m8']} | **{r['replicates']}** | {r['flags']} |")

    md += [
        "", "## 6. Enrollment-Cohort Distribution Shift (`Development` vs `Confirmation`)",
        "| Cohort Slice | Subj. | Visits | Entry Age | Female % | Edu (yr) | APOE4 Carrier % | Baseline CN/MCI/AD (%) | CSF % | MRI % |",
        "|---|---:|---:|---|---:|---|---:|---|---:|---:|",
    ]
    for r in shift_rows:
        md.append(f"| {r['cohort_slice']} | {r['n_subjects']:,} | {r['n_consultations']:,} | {r['entry_age_mean_sd']} | {r['female_pct']:.1f}% | {r['edu_years_mean_sd']} | {r['apoe4_carrier_subj_pct']}% | {r['bl_CN_pct']:.1f}/{r['bl_MCI_pct']:.1f}/{r['bl_AD_pct']:.1f} | {r['csf_visit_pct']:.1f}% | {r['mri_visit_pct']:.1f}% |")

    (E09_DIR / "RESULTS_E09.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # LaTeX snippet table
    tex = [
        "% Auto-generated by experiments/07_phase_evaluation/run_e09.py -- DO NOT HAND-EDIT",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Enrollment-cohort confirmation on held-out ADNI2/ADNI3 participants (trained solely on ADNI1/ADNIGO development data). Confirmation $p_{\\mathrm{Holm}}$ values are adjusted across the pre-specified $m=8$ confirmatory family (C2 forecasting and C3 conversion contrasts); C1 and C4 are evaluated without multiplicity thresholds.}",
        "\\label{tab:e09_confirmation}",
        "\\begin{tabular}{@{}llcccc@{}}",
        "\\toprule",
        "Claim & Endpoint / Contrast & E00f Test [95\\% CI] & E09 Confirmation [95\\% CI] & $p_{\\mathrm{Holm}}$ ($m=8$) & Replicates \\\\",
        "\\midrule",
    ]
    for r in rep_rows:
        cid = r["claim_id"].replace("_", "\\_")
        desc = r["description"].replace("_", "\\_").replace("<=", "$\\le$").replace(">=", "$\\ge$").replace("<", "$<$")
        ev0 = r["orig_e00f_val"].replace("delta=", "$\\Delta$=")
        ev1 = r["conf_e09_val"].replace("delta=", "$\\Delta$=")
        hp = r["holm_p_m8"].replace("_", "\\_")
        rep = r["replicates"]
        tex.append(f"{cid} & {desc} & {ev0} & {ev1} & {hp} & {rep} \\\\")
    tex += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
        "",
    ]
    (LATEX_DIR / "table_e09_confirmation.tex").write_text("\n".join(tex), encoding="utf-8")
    print(f"\n[FINISHED 07_phase_evaluation] Confirmation complete in {time.time() - t0:.2f}s. Outputs saved to {E09_DIR}")


if __name__ == "__main__":
    main()
