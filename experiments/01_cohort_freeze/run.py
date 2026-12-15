"""
01_cohort_freeze/run.py
=================
Frozen single-run re-evaluation and reconciliation across all NetMAHIB manuscript models.
- Reads ONLY from D:\family\MiniProject\Allele Prediction\{server,data,research_paper}
- Writes aggregate results to experiments/01_cohort_freeze/results/
- Writes subject-level predictions strictly to experiments/cached_predictions/
- Asserts zero subject overlap across splits and zero FORBIDDEN_FEATURES leakage
- Uses patient-cluster bootstrap (B=1000, seed=42) and cluster-swap permutation tests (P=10000)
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
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from catboost import CatBoostClassifier, CatBoostRegressor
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
from sklearn.preprocessing import MinMaxScaler

warnings.filterwarnings("ignore")

E00_DIR = Path(__file__).resolve().parent
EXP_DIR = E00_DIR.parent
RESULTS_DIR = E00_DIR / "results"
PRIVATE_DIR = EXP_DIR / "cached_predictions"
sys.path.insert(0, str(EXP_DIR))

from common.loaders import (
    assert_zero_forbidden,
    get_time_axis_df,
    import_twin_constants,
    load_and_verify_splits,
    load_config,
    load_unified_visits,
    sha256_file,
)
from common.metrics import (
    cluster_bootstrap_ci,
    cluster_bootstrap_macro_f1_fast,
    cluster_bootstrap_mae_fast,
    compute_binary_calibration,
    compute_mean_entropy,
    compute_multiclass_ece,
    compute_pr_auc,
    fast_macro_f1_from_cm,
    paired_cluster_bootstrap_and_perm,
    softmax,
)

LABEL_NAMES = ["CN", "MCI", "AD"]


def cluster_swap_perm_macro_f1_p(
    subject_ids: np.ndarray,
    y_true: np.ndarray,
    preds_a: np.ndarray,
    preds_b: np.ndarray,
    n_perm: int = 10000,
    seed: int = 42,
) -> Tuple[float, float, float, float]:
    """Exact paired cluster-swap permutation + paired cluster bootstrap on 3-class Macro-F1 via per-subject confusion matrices."""
    unique_sids = np.unique(subject_ids)
    n_subs = len(unique_sids)
    cms_a = np.zeros((n_subs, 3, 3), dtype=np.int64)
    cms_b = np.zeros((n_subs, 3, 3), dtype=np.int64)
    for k, s in enumerate(unique_sids):
        idx = np.where(subject_ids == s)[0]
        for yt, pa, pb in zip(y_true[idx], preds_a[idx], preds_b[idx]):
            cms_a[k, int(yt), int(pa)] += 1
            cms_b[k, int(yt), int(pb)] += 1

    obs_delta = fast_macro_f1_from_cm(cms_b.sum(axis=0)) - fast_macro_f1_from_cm(cms_a.sum(axis=0))
    rng = np.random.default_rng(seed)

    # Cluster bootstrap CI
    boot_deltas = []
    for _ in range(1000):
        draw = rng.integers(0, n_subs, size=n_subs)
        ca = cms_a[draw].sum(axis=0)
        cb = cms_b[draw].sum(axis=0)
        if np.any(ca.sum(axis=1) == 0):
            continue
        boot_deltas.append(fast_macro_f1_from_cm(cb) - fast_macro_f1_from_cm(ca))
    lo, hi = np.percentile(boot_deltas, [2.5, 97.5]) if boot_deltas else (obs_delta, obs_delta)

    # Vectorized cluster-swap permutation p-value
    diff_cms = cms_b - cms_a  # shape (n_subs, 3, 3)
    tot_sum = (cms_a + cms_b).sum(axis=0)  # invariant per permutation!
    # Vectorized over batches of permutations
    ge_count = 0
    batch = 500
    for start in range(0, n_perm, batch):
        bs = min(batch, n_perm - start)
        signs = rng.choice([-1, 1], size=(bs, n_subs, 1, 1))
        d_mat = (signs * diff_cms[None, :, :, :]).sum(axis=1)  # (bs, 3, 3)
        ca_p = (tot_sum[None, :, :] - d_mat) // 2
        cb_p = (tot_sum[None, :, :] + d_mat) // 2
        for j in range(bs):
            d = fast_macro_f1_from_cm(cb_p[j]) - fast_macro_f1_from_cm(ca_p[j])
            if abs(d) >= abs(obs_delta) - 1e-12:
                ge_count += 1
    p_perm = float((ge_count + 1) / (n_perm + 1))
    return obs_delta, float(lo), float(hi), p_perm


def cluster_swap_perm_acc_p(
    subject_ids: np.ndarray,
    y_true: np.ndarray,
    preds_a: np.ndarray,
    preds_b: np.ndarray,
    n_perm: int = 10000,
    seed: int = 42,
) -> float:
    """Exact fast cluster sign-flip permutation p-value for accuracy."""
    corr_a = (preds_a == y_true).astype(float)
    corr_b = (preds_b == y_true).astype(float)
    unique_sids = np.unique(subject_ids)
    n_subs = len(unique_sids)
    diffs = np.array([(corr_b[subject_ids == s] - corr_a[subject_ids == s]).sum() for s in unique_sids])
    obs = abs(diffs.sum())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n_subs))
    perm_stats = np.abs(signs @ diffs)
    return float((np.sum(perm_stats >= obs - 1e-12) + 1) / (n_perm + 1))


# =============================================================================
# 4a. MODEL A (Cross-sectional Staging)
# =============================================================================

def eval_model_a(cfg: dict, df_train: pd.DataFrame, df_val: pd.DataFrame, df_test: pd.DataFrame,
                 FEATURE_TIERS: dict, FORBIDDEN: list) -> dict:
    print("\n[4a] Evaluating Model A (saved stager_model.cbm + variant audits) ...")
    weights_dir = Path(cfg["paths"]["weights_dir"])
    repo_root = Path(cfg["paths"]["repo_root"])
    seed = cfg["seed"]
    n_boot = cfg["n_bootstrap"]

    stager = CatBoostClassifier()
    stager.load_model(str(weights_dir / "stager_model.cbm"))
    with open(weights_dir / "stager_meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    feat_list = meta["feature_list"]
    assert_zero_forbidden(feat_list, FORBIDDEN, "Model A stager_model.cbm")
    temp = float(meta["temperature"])

    for c in feat_list:
        if c not in df_test.columns:
            df_test[c] = np.nan

    y_true = df_test["DX_label"].values
    sids = df_test["subject_id"].values
    n_visits = len(df_test)
    n_subjects = int(df_test["subject_id"].nunique())

    def predict_tier(df_in: pd.DataFrame, tier: str, model_obj=stager, T=temp, f_list=feat_list) -> np.ndarray:
        allowed = set(FEATURE_TIERS[tier])
        X = df_in[f_list].astype(float).copy()
        for c in f_list:
            if c not in allowed:
                X[c] = np.nan
        logits = model_obj.predict(X, prediction_type="RawFormulaVal")
        return softmax(logits, temperature=T)

    tier_rows = []
    tier_probs_cache = {}
    for tier in ["T1", "T1b", "T2a", "T2b", "T3", "T4", "T2b_MRI"]:
        probs = predict_tier(df_test, tier)
        tier_probs_cache[tier] = probs
        preds = probs.argmax(axis=1)

        acc = float(accuracy_score(y_true, preds))
        bacc = float(balanced_accuracy_score(y_true, preds))
        mf1, f1_lo, f1_hi = cluster_bootstrap_macro_f1_fast(
            sids, y_true, preds, n_boot=n_boot, seed=seed,
        )
        ece = compute_multiclass_ece(probs, y_true, n_bins=cfg["n_ece_bins"])
        ent = compute_mean_entropy(probs)
        cm = confusion_matrix(y_true, preds, labels=[0, 1, 2])
        cr = classification_report(y_true, preds, labels=[0, 1, 2], target_names=LABEL_NAMES, zero_division=0, output_dict=True)

        row = {
            "tier": tier,
            "n_visits": n_visits,
            "n_subjects": n_subjects,
            "accuracy": round(acc, 4),
            "balanced_accuracy": round(bacc, 4),
            "macro_f1": round(mf1, 4),
            "macro_f1_ci_lo": round(f1_lo, 4),
            "macro_f1_ci_hi": round(f1_hi, 4),
            "recall_CN": round(float(cr["CN"]["recall"]), 4),
            "recall_MCI": round(float(cr["MCI"]["recall"]), 4),
            "recall_AD": round(float(cr["AD"]["recall"]), 4),
            "precision_CN": round(float(cr["CN"]["precision"]), 4),
            "precision_MCI": round(float(cr["MCI"]["precision"]), 4),
            "precision_AD": round(float(cr["AD"]["precision"]), 4),
            "ece": round(ece, 4),
            "mean_entropy": round(ent, 4),
            "cm_CN_CN": int(cm[0, 0]), "cm_CN_MCI": int(cm[0, 1]), "cm_CN_AD": int(cm[0, 2]),
            "cm_MCI_CN": int(cm[1, 0]), "cm_MCI_MCI": int(cm[1, 1]), "cm_MCI_AD": int(cm[1, 2]),
            "cm_AD_CN": int(cm[2, 0]), "cm_AD_MCI": int(cm[2, 1]), "cm_AD_AD": int(cm[2, 2]),
        }
        tier_rows.append(row)
        print(f"  {tier:<8} | N={n_visits} ({n_subjects}) | Acc={acc:.4f} | BalAcc={bacc:.4f} | "
              f"F1={mf1:.4f} [{f1_lo:.4f}, {f1_hi:.4f}] | Rec=({row['recall_CN']:.3f},{row['recall_MCI']:.3f},{row['recall_AD']:.3f}) | ECE={ece:.4f}")

    pd.DataFrame(tier_rows).to_csv(RESULTS_DIR / "model_a_tiers.csv", index=False)

    # Save subject-level test predictions strictly to cached_predictions/
    priv_a = df_test[["subject_id", "visit_month", "DX_label"]].copy()
    priv_a["pred_T4"] = tier_probs_cache["T4"].argmax(axis=1)
    priv_a["prob_T4_CN"] = tier_probs_cache["T4"][:, 0]
    priv_a["prob_T4_MCI"] = tier_probs_cache["T4"][:, 1]
    priv_a["prob_T4_AD"] = tier_probs_cache["T4"][:, 2]
    priv_a.to_csv(PRIVATE_DIR / "model_a_test_predictions.csv", index=False)

    # Variant audit: tier-specific T1/T1b (if present) + Model A with clinical rules + Model A v2 (17-feat)
    variant_rows = []
    for t_name, cbm_path in [
        ("tier_specific_T1", repo_root / "research_paper/validation/stager_T1.cbm"),
        ("tier_specific_T1b", repo_root / "research_paper/validation/stager_T1b.cbm"),
    ]:
        if cbm_path.exists():
            m_sub = CatBoostClassifier()
            m_sub.load_model(str(cbm_path))
            f_sub = m_sub.feature_names_
            assert_zero_forbidden(f_sub, FORBIDDEN, t_name)
            p_sub = softmax(m_sub.predict(df_test[f_sub].astype(float), prediction_type="RawFormulaVal"), temperature=1.0)
            pr = p_sub.argmax(axis=1)
            cr = classification_report(y_true, pr, labels=[0, 1, 2], target_names=LABEL_NAMES, zero_division=0, output_dict=True)
            mf1, lo, hi = cluster_bootstrap_ci(sids, lambda idx: f1_score(y_true[idx], pr[idx], average="macro", zero_division=0), n_boot=n_boot, seed=seed, min_classes_arr=y_true)
            variant_rows.append({
                "variant": t_name, "n_features": len(f_sub), "n_visits": n_visits, "n_subjects": n_subjects,
                "accuracy": round(float(accuracy_score(y_true, pr)), 4),
                "balanced_accuracy": round(float(balanced_accuracy_score(y_true, pr)), 4),
                "macro_f1": round(mf1, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
                "recall_CN": round(float(cr["CN"]["recall"]), 4),
                "recall_MCI": round(float(cr["MCI"]["recall"]), 4),
                "recall_AD": round(float(cr["AD"]["recall"]), 4),
            })

    # Also check Model A v2 (17 features)
    v2_path = weights_dir / "stager_model_v2.cbm"
    if v2_path.exists():
        m_v2 = CatBoostClassifier()
        m_v2.load_model(str(v2_path))
        with open(weights_dir / "stager_meta_v2.json", "r", encoding="utf-8") as f:
            meta_v2 = json.load(f)
        f_v2 = meta_v2["feature_list"]
        assert_zero_forbidden(f_v2, FORBIDDEN, "stager_model_v2.cbm")
        T_v2 = float(meta_v2.get("temperature", 1.0))
        p_v2 = softmax(m_v2.predict(df_test[f_v2].astype(float), prediction_type="RawFormulaVal"), temperature=T_v2)
        pr_v2 = p_v2.argmax(axis=1)
        cr = classification_report(y_true, pr_v2, labels=[0, 1, 2], target_names=LABEL_NAMES, zero_division=0, output_dict=True)
        mf1, lo, hi = cluster_bootstrap_ci(sids, lambda idx: f1_score(y_true[idx], pr_v2[idx], average="macro", zero_division=0), n_boot=n_boot, seed=seed, min_classes_arr=y_true)
        variant_rows.append({
            "variant": "model_A_v2_T4_full_17feat", "n_features": len(f_v2), "n_visits": n_visits, "n_subjects": n_subjects,
            "accuracy": round(float(accuracy_score(y_true, pr_v2)), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(y_true, pr_v2)), 4),
            "macro_f1": round(mf1, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
            "recall_CN": round(float(cr["CN"]["recall"]), 4),
            "recall_MCI": round(float(cr["MCI"]["recall"]), 4),
            "recall_AD": round(float(cr["AD"]["recall"]), 4),
        })

    pd.DataFrame(variant_rows).to_csv(RESULTS_DIR / "model_a_variants.csv", index=False)
    return {
        "tier_rows": tier_rows,
        "variant_rows": variant_rows,
        "stager": stager,
        "meta": meta,
        "tier_probs": tier_probs_cache,
    }


# =============================================================================
# 4b & 4c. ANCHOR BUILDER, MODEL B REGRESSION, SUBGROUPS/HISTORY, COVERAGE, CONVERSION
# =============================================================================

def build_anchors_with_history(df_part: pd.DataFrame, horizon_months: int,
                               feature_cols: List[str], tol_months: float = 3.0) -> pd.DataFrame:
    """
    Fast numpy-backed equivalent of exp10_progression.build_anchors that also
    records anchor_cum_visits (1-based index in the subject's time-axis history).
    """
    REQUIRED_OBS_COLS = [c for c in ["MMSE_obs", "CDGLOBAL_obs", "TOTSCORE_obs"] if c in df_part.columns]
    rows = []
    f_cols_present = [c for c in feature_cols if c in df_part.columns]
    df_sorted = df_part.sort_values(["subject_id", "visit_month"])

    for sid, grp in df_sorted.groupby("subject_id", sort=False):
        months = grp["visit_month"].to_numpy(dtype=float)
        dxs = grp["DIAGNOSIS"].to_numpy(dtype=float)
        obs_arr = grp[REQUIRED_OBS_COLS].to_numpy(dtype=float).sum(axis=1) if REQUIRED_OBS_COLS else np.ones(len(grp))
        dates = grp["exam_date"].to_numpy() if "exam_date" in grp.columns else np.full(len(grp), pd.NaT)
        mri_obs_arr = grp["mri_obs"].to_numpy(dtype=float) if "mri_obs" in grp.columns else np.zeros(len(grp))
        targets = {
            t: (grp[t].to_numpy(dtype=float) if t in grp.columns else np.full(len(grp), np.nan))
            for t in ["MMSE", "CDGLOBAL", "TOTSCORE", "CDRSB"]
        }
        feat_mat = grp[f_cols_present].to_numpy(dtype=float) if f_cols_present else np.empty((len(grp), 0))

        n = len(months)
        for i in range(n):
            if obs_arr[i] < 1:
                continue
            m_i = months[i]
            target_m = m_i + horizon_months
            # Candidate visits strictly after anchor within +/- tol_months
            best_j = -1
            best_diff = tol_months + 1.0
            for j in range(i + 1, n):
                if months[j] <= m_i:
                    continue
                d = abs(months[j] - target_m)
                if d <= tol_months and d < best_diff:
                    best_diff = d
                    best_j = j
            if best_j == -1:
                continue

            anchor_dx = int(dxs[i])
            future_dx = int(dxs[best_j])
            converted = int(future_dx > anchor_dx)
            reversion = int(future_dx < anchor_dx)

            # Slope projection from most recent prior valid visit
            slope_proj = {}
            bounds = {"MMSE": (0.0, 30.0), "CDGLOBAL": (0.0, 3.0), "TOTSCORE": (0.0, 70.0)}
            for target, (lo_b, hi_b) in bounds.items():
                arr_t = targets[target]
                curr_val = arr_t[i]
                proj = curr_val
                if not np.isnan(curr_val) and i > 0:
                    # find last prior k < i with non-nan arr_t[k] and months[k] < m_i
                    for k in range(i - 1, -1, -1):
                        if not np.isnan(arr_t[k]):
                            dt = m_i - months[k]
                            if dt > 0:
                                s = (curr_val - arr_t[k]) / dt
                                proj = max(lo_b, min(hi_b, curr_val + s * float(horizon_months)))
                            break
                slope_proj[f"slope_{target}"] = proj

            rec = {
                "subject_id": sid,
                "anchor_month": m_i,
                "future_month": months[best_j],
                "anchor_exam_date": dates[i],
                "anchor_cum_visits": int(i + 1),
                "horizon": horizon_months,
                "anchor_dx": anchor_dx,
                "future_dx": future_dx,
                "converted": converted,
                "reversion": reversion,
                "anchor_MMSE": targets["MMSE"][i],
                "future_MMSE": targets["MMSE"][best_j],
                "anchor_CDGLOBAL": targets["CDGLOBAL"][i],
                "future_CDGLOBAL": targets["CDGLOBAL"][best_j],
                "anchor_TOTSCORE": targets["TOTSCORE"][i],
                "future_TOTSCORE": targets["TOTSCORE"][best_j],
                "anchor_CDRSB": targets["CDRSB"][i],
                "future_CDRSB": targets["CDRSB"][best_j],
                "anchor_mri_obs": int(mri_obs_arr[i]),
                **slope_proj,
            }
            for ci, col in enumerate(feature_cols):
                if col in f_cols_present:
                    idx_c = f_cols_present.index(col)
                    rec[f"feat_{col}"] = feat_mat[i, idx_c]
                else:
                    rec[f"feat_{col}"] = np.nan
            rows.append(rec)
    return pd.DataFrame(rows)


def eval_model_b_and_conversion(cfg: dict, df_train: pd.DataFrame, df_val: pd.DataFrame, df_test: pd.DataFrame,
                                FEATURE_TIERS: dict, FORBIDDEN: list) -> dict:
    print("\n[4b & 4c] Evaluating Model B (Regression, Subgroups/History, Coverage) & Conversion ...")
    weights_dir = Path(cfg["paths"]["weights_dir"])
    seed = cfg["seed"]
    n_boot = cfg["n_bootstrap"]
    n_perm = cfg["n_permutations"]
    horizons = cfg["horizons_months"]

    t2b_cols = [c if c != "MMSCORE" else "MMSE" for c in FEATURE_TIERS["T2b"]]
    assert_zero_forbidden(t2b_cols, FORBIDDEN, "Model B T2b features")

    anc_cache = {}
    reg_rows = []
    delta_audit_rows = []
    sub_hist_rows = []
    cov_rows = []
    conv_rows = []
    quint_rows = []

    priv_b_dfs = []
    priv_conv_dfs = []

    for h in horizons:
        anc_tr = build_anchors_with_history(df_train, h, t2b_cols, cfg["horizon_tolerance_months"])
        anc_va = build_anchors_with_history(df_val, h, t2b_cols, cfg["horizon_tolerance_months"])
        anc_te = build_anchors_with_history(df_test, h, t2b_cols, cfg["horizon_tolerance_months"])
        anc_cache[h] = (anc_tr, anc_va, anc_te)

        feat_cols = [f"feat_{c}" for c in t2b_cols]

        # ── 4b: Regression (MMSE, CDGLOBAL, TOTSCORE) ─────────────────────
        for target in ["MMSE", "CDGLOBAL", "TOTSCORE"]:
            gbm = CatBoostRegressor()
            gbm.load_model(str(weights_dir / f"progression_gbm_{target}_{h}m.cbm"))
            assert_zero_forbidden(gbm.feature_names_, FORBIDDEN, f"progression_gbm_{target}_{h}m")
            m_feats = gbm.feature_names_

            y_col = f"future_{target}"
            anc_col = f"anchor_{target}"
            slope_col = f"slope_{target}"

            val_valid = anc_va.dropna(subset=[y_col, anc_col]).copy()
            test_valid = anc_te.dropna(subset=[y_col, anc_col]).copy().reset_index(drop=True)

            y_v = val_valid[y_col].values.astype(float)
            p_v = gbm.predict(val_valid[m_feats].astype(float))
            val_mae = float(mean_absolute_error(y_v, p_v))

            y_t = test_valid[y_col].values.astype(float)
            pers_t = test_valid[anc_col].values.astype(float)
            slope_t = test_valid[slope_col].values.astype(float)
            sids_t = test_valid["subject_id"].values
            pred_t = gbm.predict(test_valid[m_feats].astype(float))

            err_model = np.abs(y_t - pred_t)
            err_pers = np.abs(y_t - pers_t)
            err_slope = np.abs(y_t - slope_t)
            mae_t, mae_lo, mae_hi = cluster_bootstrap_mae_fast(sids_t, err_model, n_boot=n_boot, seed=seed)
            mae_pers, pers_lo, pers_hi = cluster_bootstrap_mae_fast(sids_t, err_pers, n_boot=n_boot, seed=seed)
            mae_slope, slope_lo, slope_hi = cluster_bootstrap_mae_fast(sids_t, err_slope, n_boot=n_boot, seed=seed)

            diff_stats = paired_cluster_bootstrap_and_perm(
                sids_t,
                lambda idx: float(np.mean(err_model[idx]) - np.mean(err_pers[idx])),
                row_loss_a=err_pers,
                row_loss_b=err_model,
                n_boot=n_boot,
                n_perm=n_perm,
                seed=seed,
            )

            reg_rows.append({
                "horizon_m": h,
                "target": target,
                "n_anchors": len(test_valid),
                "n_subjects": int(test_valid["subject_id"].nunique()),
                "val_mae": round(val_mae, 4),
                "test_mae": round(mae_t, 4),
                "ci_lo": round(mae_lo, 4),
                "ci_hi": round(mae_hi, 4),
                "persistence_mae": round(mae_pers, 4),
                "slope_mae": round(mae_slope, 4),
                "delta_vs_pers": round(diff_stats["delta"], 4),
                "delta_vs_pers_lo": round(diff_stats["ci_lo"], 4),
                "delta_vs_pers_hi": round(diff_stats["ci_hi"], 4),
                "p_perm_vs_pers": round(diff_stats["p_perm"], 5),
                "beats_persistence": bool(mae_t < mae_pers),
                "beats_slope": bool(mae_t < mae_slope),
            })
            print(f"  {target:<8} @{h:2d}m | N={len(test_valid):4d} ({test_valid['subject_id'].nunique():3d} subj) | "
                  f"MAE={mae_t:.4f} [{mae_lo:.3f}, {mae_hi:.3f}] | Pers={mae_pers:.4f} | Slope={mae_slope:.4f} | p_perm={diff_stats['p_perm']:.4f}")

            # Check alternative delta weights if present
            delta_w = weights_dir / f"progression_gbm_delta_{target}_{h}m.cbm"
            if delta_w.exists():
                dgbm = CatBoostRegressor()
                dgbm.load_model(str(delta_w))
                assert_zero_forbidden(dgbm.feature_names_, FORBIDDEN, f"progression_gbm_delta_{target}_{h}m")
                d_pred_t = pers_t + dgbm.predict(test_valid[dgbm.feature_names_].astype(float))
                delta_audit_rows.append({
                    "horizon_m": h, "target": target, "n_anchors": len(test_valid),
                    "exp10_level_mae": round(mae_t, 4),
                    "saved_delta_mae": round(float(mean_absolute_error(y_t, d_pred_t)), 4),
                })

            # Prediction interval coverage (asymmetric validation-fit quantiles & symmetric validation quantile)
            res_v = y_v - p_v
            res_t = y_t - pred_t
            q05_v, q95_v = float(np.percentile(res_v, 5)), float(np.percentile(res_v, 95))
            sym_q90_v = float(np.percentile(np.abs(res_v), 90))
            cov_asym = float(np.mean((res_t >= q05_v) & (res_t <= q95_v)))
            cov_sym = float(np.mean(np.abs(res_t) <= sym_q90_v))
            cov_item = {
                "horizon_m": h, "target": target, "n_anchors": len(test_valid),
                "val_q05": round(q05_v, 4), "val_q95": round(q95_v, 4),
                "test_cov_asym_90pct": round(cov_asym * 100, 2),
                "val_sym_q90": round(sym_q90_v, 4),
                "test_cov_sym_q90_pct": round(cov_sym * 100, 2),
            }
            if target == "MMSE":
                paper_hw = {6: 1.2, 12: 1.8, 24: 2.4}[h]
                cov_item["paper_heuristic_hw"] = paper_hw
                cov_item["paper_heuristic_test_cov_pct"] = round(float(np.mean(np.abs(res_t) <= paper_hw) * 100), 2)
            cov_rows.append(cov_item)

            # Subgroup & history breakdown STRICTLY for MMSE matching (b) N & Overall identically
            if target == "MMSE":
                test_valid["abs_err"] = err_model
                test_valid["pred_MMSE"] = pred_t
                priv_b_dfs.append(test_valid[["subject_id", "anchor_month", "horizon", "anchor_dx", "anchor_cum_visits", "anchor_MMSE", "future_MMSE", "pred_MMSE", "abs_err"]])

                # Stage subgroups (CN=1, MCI=2, AD=3)
                for dx_code, dx_name in [(1, "CN"), (2, "MCI"), (3, "AD")]:
                    sub = test_valid[test_valid["anchor_dx"] == dx_code]
                    m_sub, lo_s, hi_s = cluster_bootstrap_mae_fast(
                        sub["subject_id"].values, sub["abs_err"].values, n_boot=n_boot, seed=seed,
                    )
                    sub_hist_rows.append({
                        "horizon_m": h, "dimension": "baseline_stage", "stratum": dx_name,
                        "n_anchors": len(sub), "n_subjects": int(sub["subject_id"].nunique()),
                        "mae": round(m_sub, 4), "ci_lo": round(lo_s, 4), "ci_hi": round(hi_s, 4),
                    })

                # Consultation history (cumulative time-axis visits up to & including anchor visit)
                hist_bins = [
                    ("1_visit (0 prior)", test_valid["anchor_cum_visits"] == 1),
                    ("2_visits (1 prior)", test_valid["anchor_cum_visits"] == 2),
                    (">=3_visits (>=2 prior)", test_valid["anchor_cum_visits"] >= 3),
                ]
                for h_label, h_mask in hist_bins:
                    sub = test_valid[h_mask]
                    m_sub, lo_s, hi_s = cluster_bootstrap_mae_fast(
                        sub["subject_id"].values, sub["abs_err"].values, n_boot=n_boot, seed=seed,
                    )
                    sub_hist_rows.append({
                        "horizon_m": h, "dimension": "consultation_history", "stratum": h_label,
                        "n_anchors": len(sub), "n_subjects": int(sub["subject_id"].nunique()),
                        "mae": round(m_sub, 4), "ci_lo": round(lo_s, 4), "ci_hi": round(hi_s, 4),
                    })

                # Overall matching (b) identically
                sub_hist_rows.append({
                    "horizon_m": h, "dimension": "overall", "stratum": "Overall (matches 4b)",
                    "n_anchors": len(test_valid), "n_subjects": int(test_valid["subject_id"].nunique()),
                    "mae": round(mae_t, 4), "ci_lo": round(mae_lo, 4), "ci_hi": round(mae_hi, 4),
                })

        # ── 4c: Conversion Models (6, 12, 24m) ────────────────────────────
        clf = CatBoostClassifier()
        clf.load_model(str(weights_dir / f"progression_gbm_conv_{h}m.cbm"))
        assert_zero_forbidden(clf.feature_names_, FORBIDDEN, f"progression_gbm_conv_{h}m")
        c_feats = clf.feature_names_

        # Cohort A: exact exp10 matched cohort (non-AD & anchor_MMSE non-null so LogisticRegression baseline uses identical rows)
        tr_notad = anc_tr[anc_tr["anchor_dx"] < 3].dropna(subset=["anchor_dx", "anchor_MMSE", "converted"]).copy()
        te_notad = anc_te[anc_te["anchor_dx"] < 3].dropna(subset=["anchor_dx", "anchor_MMSE", "converted"]).copy().reset_index(drop=True)

        lr_base = LogisticRegression(random_state=seed)
        lr_base.fit(tr_notad[["anchor_dx", "anchor_MMSE"]], tr_notad["converted"].values)
        p_base = lr_base.predict_proba(te_notad[["anchor_dx", "anchor_MMSE"]])[:, 1]
        y_c = te_notad["converted"].values
        s_c = te_notad["subject_id"].values
        p_gbm = clf.predict_proba(te_notad[c_feats].astype(float))[:, 1]

        auc_gbm, auc_lo, auc_hi = cluster_bootstrap_ci(
            s_c, lambda idx: roc_auc_score(y_c[idx], p_gbm[idx]),
            n_boot=n_boot, seed=seed, min_classes_arr=y_c,
        )
        auc_base, base_lo, base_hi = cluster_bootstrap_ci(
            s_c, lambda idx: roc_auc_score(y_c[idx], p_base[idx]),
            n_boot=n_boot, seed=seed, min_classes_arr=y_c,
        )
        pr_auc = compute_pr_auc(y_c, p_gbm)
        cal = compute_binary_calibration(y_c, p_gbm, n_bins=5)

        conv_rows.append({
            "cohort_def": "exp10_matched_notAD_MMSE_nonnull",
            "horizon_m": h,
            "n_anchors": len(te_notad),
            "n_subjects": int(te_notad["subject_id"].nunique()),
            "n_events": int(y_c.sum()),
            "event_rate_pct": round(float(y_c.mean() * 100), 2),
            "n_reversions": int(te_notad["reversion"].sum()),
            "auroc": round(auc_gbm, 4),
            "auroc_ci_lo": round(auc_lo, 4),
            "auroc_ci_hi": round(auc_hi, 4),
            "pr_auc": round(pr_auc, 4),
            "brier": round(cal["brier"], 4),
            "bss": round(cal["bss"], 4),
            "ece": round(cal["ece"], 4),
            "baseline_stage_mmse_auroc": round(auc_base, 4),
            "baseline_ci_lo": round(base_lo, 4),
            "baseline_ci_hi": round(base_hi, 4),
        })
        print(f"  CONV @{h:2d}m (exp10 matched) | N={len(te_notad)} ({int(y_c.sum())} events, {te_notad['subject_id'].nunique()} subj) | "
              f"AUROC={auc_gbm:.4f} [{auc_lo:.4f}, {auc_hi:.4f}] | PR-AUC={pr_auc:.4f} | BSS={cal['bss']:+.4f} | ECE={cal['ece']:.4f} | Base={auc_base:.4f}")

        # Private predictions
        te_notad_priv = te_notad[["subject_id", "anchor_month", "horizon", "anchor_dx", "future_dx", "converted"]].copy()
        te_notad_priv["pred_prob"] = p_gbm
        priv_conv_dfs.append(te_notad_priv)

        # Cohort B: ALL non-demented anchors without dropping anchor_MMSE.isna() (for reconciliation)
        te_all_nd = anc_te[anc_te["anchor_dx"] < 3].dropna(subset=["converted"]).copy().reset_index(drop=True)
        y_all = te_all_nd["converted"].values
        s_all = te_all_nd["subject_id"].values
        p_all = clf.predict_proba(te_all_nd[c_feats].astype(float))[:, 1]
        auc_all, all_lo, all_hi = cluster_bootstrap_ci(
            s_all, lambda idx: roc_auc_score(y_all[idx], p_all[idx]),
            n_boot=n_boot, seed=seed, min_classes_arr=y_all,
        )
        cal_all = compute_binary_calibration(y_all, p_all, n_bins=5)
        conv_rows.append({
            "cohort_def": "all_notAD_anchors",
            "horizon_m": h,
            "n_anchors": len(te_all_nd),
            "n_subjects": int(te_all_nd["subject_id"].nunique()),
            "n_events": int(y_all.sum()),
            "event_rate_pct": round(float(y_all.mean() * 100), 2),
            "n_reversions": int(te_all_nd["reversion"].sum()),
            "auroc": round(auc_all, 4),
            "auroc_ci_lo": round(all_lo, 4),
            "auroc_ci_hi": round(all_hi, 4),
            "pr_auc": round(compute_pr_auc(y_all, p_all), 4),
            "brier": round(cal_all["brier"], 4),
            "bss": round(cal_all["bss"], 4),
            "ece": round(cal_all["ece"], 4),
            "baseline_stage_mmse_auroc": np.nan,
            "baseline_ci_lo": np.nan,
            "baseline_ci_hi": np.nan,
        })

        # Quintiles on exp10 matched cohort:
        # (1) Empirical rank quintiles (equal-count Q1..Q5 on test probabilities)
        q_idx = pd.qcut(pd.Series(p_gbm).rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
        for q in [1, 2, 3, 4, 5]:
            mask = (q_idx == q).values
            cnt = int(mask.sum())
            ev = int(y_c[mask].sum())
            quint_rows.append({
                "scheme": "empirical_rank_quintiles", "horizon_m": h, "quintile": f"Q{q}",
                "prob_range": f"[{p_gbm[mask].min():.3f}, {p_gbm[mask].max():.3f}]",
                "n_anchors": cnt, "n_events": ev, "observed_rate_pct": round(100.0 * ev / max(1, cnt), 2),
                "mean_pred_prob": round(float(p_gbm[mask].mean()), 4),
            })

        # (2) Thesis fixed probability thresholds (<=0.08, 0.08-0.18, 0.18-0.35, 0.35-0.58, >0.58)
        fixed_bins = [
            ("<=0.08", p_gbm <= 0.08),
            ("(0.08, 0.18]", (p_gbm > 0.08) & (p_gbm <= 0.18)),
            ("(0.18, 0.35]", (p_gbm > 0.18) & (p_gbm <= 0.35)),
            ("(0.35, 0.58]", (p_gbm > 0.35) & (p_gbm <= 0.58)),
            (">0.58", p_gbm > 0.58),
        ]
        for idx_q, (lbl, m_b) in enumerate(fixed_bins, 1):
            cnt = int(m_b.sum())
            ev = int(y_c[m_b].sum()) if cnt > 0 else 0
            quint_rows.append({
                "scheme": "fixed_paper_cutoffs", "horizon_m": h, "quintile": f"Bin{idx_q}",
                "prob_range": lbl, "n_anchors": cnt, "n_events": ev,
                "observed_rate_pct": round(100.0 * ev / cnt, 2) if cnt > 0 else np.nan,
                "mean_pred_prob": round(float(p_gbm[m_b].mean()), 4) if cnt > 0 else np.nan,
            })

    pd.DataFrame(reg_rows).to_csv(RESULTS_DIR / "model_b_regression.csv", index=False)
    pd.DataFrame(delta_audit_rows).to_csv(RESULTS_DIR / "model_b_delta_weights_audit.csv", index=False)
    pd.DataFrame(sub_hist_rows).to_csv(RESULTS_DIR / "model_b_subgroups_history.csv", index=False)
    pd.DataFrame(cov_rows).to_csv(RESULTS_DIR / "model_b_coverage.csv", index=False)
    pd.DataFrame(conv_rows).to_csv(RESULTS_DIR / "conversion_metrics.csv", index=False)
    pd.DataFrame(quint_rows).to_csv(RESULTS_DIR / "conversion_quintiles.csv", index=False)

    pd.concat(priv_b_dfs, ignore_index=True).to_csv(PRIVATE_DIR / "model_b_mmse_test_predictions.csv", index=False)
    pd.concat(priv_conv_dfs, ignore_index=True).to_csv(PRIVATE_DIR / "conversion_test_predictions.csv", index=False)

    return {
        "anc_cache": anc_cache,
        "reg_rows": reg_rows,
        "delta_audit_rows": delta_audit_rows,
        "sub_hist_rows": sub_hist_rows,
        "cov_rows": cov_rows,
        "conv_rows": conv_rows,
        "quint_rows": quint_rows,
    }


# =============================================================================
# 4d. PAIRED MODALITY ABLATIONS (CSF, MRI, Vitals)
# =============================================================================

def build_vitals_table(vitals_csv: Path) -> pd.DataFrame:
    """Clean VITALS parsing matching eval_vitals_features.py rules."""
    vitals = pd.read_csv(vitals_csv, low_memory=False).dropna(subset=["PTID"]).copy()
    vitals["vitals_date"] = pd.to_datetime(vitals["VISDATE"], errors="coerce")

    w_kg = vitals["VSWEIGHT"].copy()
    is_lbs = (vitals["VSWTUNIT"] == 1.0) | ((vitals["VSWTUNIT"].isna()) & (w_kg > 110))
    w_kg[is_lbs] = w_kg[is_lbs] * 0.453592
    w_kg[(w_kg < 30) | (w_kg > 200)] = np.nan
    vitals["weight_kg"] = w_kg

    h_m = vitals["VSHEIGHT"].copy()
    is_in = (vitals["VSHTUNIT"] == 1.0) | ((vitals["VSHTUNIT"].isna()) & (h_m > 45) & (h_m < 90))
    is_cm = (vitals["VSHTUNIT"] == 2.0) | ((vitals["VSHTUNIT"].isna()) & (h_m >= 120))
    h_m[is_in] = h_m[is_in] * 0.0254
    h_m[is_cm] = h_m[is_cm] * 0.01
    h_m[(h_m < 1.2) | (h_m > 2.2)] = np.nan
    vitals["height_m"] = h_m

    subj_h = vitals.groupby("PTID")["height_m"].first()
    vitals["height_m"] = vitals["height_m"].fillna(vitals["PTID"].map(subj_h))

    bmi = vitals["weight_kg"] / (vitals["height_m"] ** 2)
    bmi[(bmi < 12.0) | (bmi > 60.0)] = np.nan
    vitals["BMI"] = bmi

    sbp = vitals["VSBPSYS"].copy()
    sbp[(sbp < 60) | (sbp > 240)] = np.nan
    vitals["systolic_bp"] = sbp

    dbp = vitals["VSBPDIA"].copy()
    dbp[(dbp < 30) | (dbp > 150)] = np.nan
    vitals["diastolic_bp"] = dbp

    v_clean = vitals[["PTID", "vitals_date", "BMI", "systolic_bp", "diastolic_bp"]].dropna(subset=["vitals_date"]).copy()
    v_clean = v_clean.rename(columns={"PTID": "subject_id"}).sort_values(["vitals_date", "subject_id"]).reset_index(drop=True)
    v_clean["subject_id"] = v_clean["subject_id"].astype(str)
    return v_clean


def merge_vitals_backward(df: pd.DataFrame, v_clean: pd.DataFrame) -> pd.DataFrame:
    """Strictly backward merge_asof on (subject_id, exam_date) so no future vitals leak."""
    out = df.copy()
    out["_orig_idx"] = np.arange(len(out))
    out["_visit_dt"] = pd.to_datetime(out["exam_date"], errors="coerce")
    out["subject_id"] = out["subject_id"].astype(str)

    valid = out[out["_visit_dt"].notna()].sort_values("_visit_dt").copy()
    invalid = out[out["_visit_dt"].isna()].copy()

    merged = pd.merge_asof(
        valid, v_clean, by="subject_id",
        left_on="_visit_dt", right_on="vitals_date",
        direction="backward",
    )
    if not invalid.empty:
        for c in ["BMI", "systolic_bp", "diastolic_bp"]:
            invalid[c] = np.nan
        merged = pd.concat([merged, invalid], ignore_index=True)

    merged = merged.sort_values("_orig_idx").reset_index(drop=True)
    merged["vitals_obs"] = (merged["BMI"].notna() | merged["systolic_bp"].notna() | merged["diastolic_bp"].notna()).astype(int)
    return merged.drop(columns=["_orig_idx", "_visit_dt", "vitals_date"], errors="ignore")


def eval_paired_ablations(cfg: dict, df_train: pd.DataFrame, df_val: pd.DataFrame, df_test: pd.DataFrame,
                          model_a_out: dict, anc_cache: dict, FEATURE_TIERS: dict, FORBIDDEN: list) -> dict:
    print("\n[4d] Running Paired Modality Ablations (Staging + 12m MMSE Forecasting) ...")
    seed = cfg["seed"]
    n_boot = cfg["n_bootstrap"]
    n_perm = cfg["n_permutations"]
    weights_dir = Path(cfg["paths"]["weights_dir"])
    stager = model_a_out["stager"]
    meta = model_a_out["meta"]
    temp = float(meta["temperature"])
    f_list = meta["feature_list"]

    def tier_probs_sub(sub_df: pd.DataFrame, tier: str) -> np.ndarray:
        allowed = set(FEATURE_TIERS[tier])
        X = sub_df[f_list].astype(float).copy()
        for c in f_list:
            if c not in allowed:
                X[c] = np.nan
        return softmax(stager.predict(X, prediction_type="RawFormulaVal"), temperature=temp)

    ablation_rows = []
    # 1. Staging paired contrasts
    staging_specs = [
        ("Staging: CSF (T3 vs T2b) [ABETA non-null]", df_test["ABETA"].notna(), "T2b", "T3"),
        ("Staging: Isolated MRI (T2b+MRI vs T2b) [mri_obs==1]", df_test["mri_obs"] == 1, "T2b", "T2b_MRI"),
        ("Staging: Multimodal (T4 vs T2b) [mri_obs==1]", df_test["mri_obs"] == 1, "T2b", "T4"),
        ("Staging: Complete CSF+MRI (T4 vs T2b) [ABETA & mri_obs==1]", df_test["ABETA"].notna() & (df_test["mri_obs"] == 1), "T2b", "T4"),
    ]
    for name, mask, tier_a, tier_b in staging_specs:
        sub = df_test[mask].copy().reset_index(drop=True)
        y = sub["DX_label"].values
        sids = sub["subject_id"].values
        pa = tier_probs_sub(sub, tier_a)
        pb = tier_probs_sub(sub, tier_b)
        pred_a = pa.argmax(axis=1)
        pred_b = pb.argmax(axis=1)

        f1_a = float(f1_score(y, pred_a, average="macro", zero_division=0))
        f1_b = float(f1_score(y, pred_b, average="macro", zero_division=0))
        d_obs, ci_lo, ci_hi, p_perm_exact = cluster_swap_perm_macro_f1_p(
            sids, y, pred_a, pred_b, n_perm=n_perm, seed=seed,
        )
        ablation_rows.append({
            "contrast": name, "metric": "Macro-F1",
            "n_visits": len(sub), "n_subjects": int(sub["subject_id"].nunique()),
            "base_val": round(f1_a, 4), "aug_val": round(f1_b, 4),
            "delta": round(d_obs, 4), "ci_lo": round(ci_lo, 4), "ci_hi": round(ci_hi, 4),
            "p_perm": round(p_perm_exact, 5), "significant_p05": bool(p_perm_exact < 0.05),
        })
        print(f"  {name}: N={len(sub)} ({sub['subject_id'].nunique()} subj) | {f1_a:.4f}->{f1_b:.4f} | "
              f"delta={d_obs:+.4f} [{ci_lo:.4f}, {ci_hi:.4f}] | p_perm={p_perm_exact:.4f}")

    # 2. 12m MMSE Forecast: With vs Without FreeSurfer MRI (exact exp10 protocol + mri_obs==1 subset)
    t4_cols = [c if c != "MMSCORE" else "MMSE" for c in FEATURE_TIERS["T4"]]
    assert_zero_forbidden(t4_cols, FORBIDDEN, "Model B T4 MRI ablation")
    anc_tr_mri = build_anchors_with_history(df_train, 12, t4_cols, cfg["horizon_tolerance_months"])
    anc_va_mri = build_anchors_with_history(df_val, 12, t4_cols, cfg["horizon_tolerance_months"])
    anc_te_mri = build_anchors_with_history(df_test, 12, t4_cols, cfg["horizon_tolerance_months"])

    f_t4 = [f"feat_{c}" for c in t4_cols]
    tr_m = anc_tr_mri.dropna(subset=["future_MMSE"])
    va_m = anc_va_mri.dropna(subset=["future_MMSE"])
    gbm_mri = CatBoostRegressor(
        iterations=400, depth=5, learning_rate=0.05,
        loss_function="MAE", random_seed=seed, verbose=0, early_stopping_rounds=40,
    )
    gbm_mri.fit(tr_m[f_t4].astype(float), tr_m["future_MMSE"].values,
                eval_set=(va_m[f_t4].astype(float), va_m["future_MMSE"].values), verbose=False)

    gbm_nomri = CatBoostRegressor()
    gbm_nomri.load_model(str(weights_dir / "progression_gbm_MMSE_12m.cbm"))
    f_nomri = gbm_nomri.feature_names_

    for subset_lbl, sub_te in [
        ("Forecast 12m MMSE: +MRI vs Base (all valid test anchors)", anc_te_mri.dropna(subset=["future_MMSE", "anchor_MMSE"]).copy()),
        ("Forecast 12m MMSE: +MRI vs Base (mri_obs==1 anchors only)", anc_te_mri[anc_te_mri["anchor_mri_obs"] == 1].dropna(subset=["future_MMSE", "anchor_MMSE"]).copy()),
    ]:
        y_m = sub_te["future_MMSE"].values.astype(float)
        s_m = sub_te["subject_id"].values
        p_no = gbm_nomri.predict(sub_te[f_nomri].astype(float))
        p_wi = gbm_mri.predict(sub_te[f_t4].astype(float))
        err_no = np.abs(y_m - p_no)
        err_wi = np.abs(y_m - p_wi)
        res = paired_cluster_bootstrap_and_perm(
            s_m, lambda idx: float(np.mean(err_wi[idx]) - np.mean(err_no[idx])),
            row_loss_a=err_no, row_loss_b=err_wi, n_boot=n_boot, n_perm=n_perm, seed=seed,
        )
        ablation_rows.append({
            "contrast": subset_lbl, "metric": "MAE",
            "n_visits": len(sub_te), "n_subjects": int(sub_te["subject_id"].nunique()),
            "base_val": round(float(np.mean(err_no)), 4), "aug_val": round(float(np.mean(err_wi)), 4),
            "delta": round(res["delta"], 4), "ci_lo": round(res["ci_lo"], 4), "ci_hi": round(res["ci_hi"], 4),
            "p_perm": round(res["p_perm"], 5), "significant_p05": bool(res["p_perm"] < 0.05),
        })
        print(f"  {subset_lbl}: N={len(sub_te)} ({sub_te['subject_id'].nunique()} subj) | {np.mean(err_no):.4f}->{np.mean(err_wi):.4f} | "
              f"delta={res['delta']:+.4f} [{res['ci_lo']:.4f}, {res['ci_hi']:.4f}] | p_perm={res['p_perm']:.4f}")

    # 3. 12m MMSE Forecast: With vs Without Vitals (BMI, SBP, DBP properly backward-joined by exam_date)
    v_clean = build_vitals_table(Path(cfg["paths"]["vitals_csv"]))
    df_tr_v = merge_vitals_backward(df_train, v_clean)
    df_va_v = merge_vitals_backward(df_val, v_clean)
    df_te_v = merge_vitals_backward(df_test, v_clean)

    t2b_cols = [c if c != "MMSCORE" else "MMSE" for c in FEATURE_TIERS["T2b"]]
    vitals_cols = t2b_cols + ["BMI", "systolic_bp", "diastolic_bp", "vitals_obs"]
    assert_zero_forbidden(vitals_cols, FORBIDDEN, "Vitals ablation")

    anc_tr_v = build_anchors_with_history(df_tr_v, 12, vitals_cols, cfg["horizon_tolerance_months"]).dropna(subset=["future_MMSE", "anchor_MMSE"])
    anc_va_v = build_anchors_with_history(df_va_v, 12, vitals_cols, cfg["horizon_tolerance_months"]).dropna(subset=["future_MMSE", "anchor_MMSE"])
    anc_te_v = build_anchors_with_history(df_te_v, 12, vitals_cols, cfg["horizon_tolerance_months"]).dropna(subset=["future_MMSE", "anchor_MMSE"])

    f_base_v = [f"feat_{c}" for c in t2b_cols]
    f_plus_v = [f"feat_{c}" for c in vitals_cols]

    m_vbase = CatBoostRegressor(iterations=400, depth=5, learning_rate=0.05, loss_function="MAE", random_seed=seed, verbose=0, early_stopping_rounds=40)
    m_vbase.fit(anc_tr_v[f_base_v].astype(float), anc_tr_v["future_MMSE"].values, eval_set=(anc_va_v[f_base_v].astype(float), anc_va_v["future_MMSE"].values), verbose=False)

    m_vplus = CatBoostRegressor(iterations=400, depth=5, learning_rate=0.05, loss_function="MAE", random_seed=seed, verbose=0, early_stopping_rounds=40)
    m_vplus.fit(anc_tr_v[f_plus_v].astype(float), anc_tr_v["future_MMSE"].values, eval_set=(anc_va_v[f_plus_v].astype(float), anc_va_v["future_MMSE"].values), verbose=False)

    for lbl_v, sub_v in [
        ("Forecast 12m MMSE: +Vitals vs Base (all valid test anchors)", anc_te_v),
        ("Forecast 12m MMSE: +Vitals vs Base (vitals_obs==1 anchors only)", anc_te_v[anc_te_v["feat_vitals_obs"] == 1]),
    ]:
        y_v = sub_v["future_MMSE"].values.astype(float)
        s_v = sub_v["subject_id"].values
        err_vb = np.abs(y_v - m_vbase.predict(sub_v[f_base_v].astype(float)))
        err_vp = np.abs(y_v - m_vplus.predict(sub_v[f_plus_v].astype(float)))
        res_v = paired_cluster_bootstrap_and_perm(
            s_v, lambda idx: float(np.mean(err_vp[idx]) - np.mean(err_vb[idx])),
            row_loss_a=err_vb, row_loss_b=err_vp, n_boot=n_boot, n_perm=n_perm, seed=seed,
        )
        ablation_rows.append({
            "contrast": lbl_v, "metric": "MAE",
            "n_visits": len(sub_v), "n_subjects": int(sub_v["subject_id"].nunique()),
            "base_val": round(float(np.mean(err_vb)), 4), "aug_val": round(float(np.mean(err_vp)), 4),
            "delta": round(res_v["delta"], 4), "ci_lo": round(res_v["ci_lo"], 4), "ci_hi": round(res_v["ci_hi"], 4),
            "p_perm": round(res_v["p_perm"], 5), "significant_p05": bool(res_v["p_perm"] < 0.05),
        })
        print(f"  {lbl_v}: N={len(sub_v)} ({sub_v['subject_id'].nunique()} subj) | {np.mean(err_vb):.4f}->{np.mean(err_vp):.4f} | "
              f"delta={res_v['delta']:+.4f} [{res_v['ci_lo']:.4f}, {res_v['ci_hi']:.4f}] | p_perm={res_v['p_perm']:.4f}")

    pd.DataFrame(ablation_rows).to_csv(RESULTS_DIR / "paired_ablations.csv", index=False)
    return {"ablation_rows": ablation_rows, "df_te_vitals_cov_pct": round(float(df_te_v["vitals_obs"].mean() * 100), 2)}


# =============================================================================
# 4e. SEQUENCE COMPARISON ON IDENTICAL WINDOWS (BiLSTM zero/sentinel/mask, GRU, CatBoost)
# =============================================================================

class SeqClassifier(nn.Module):
    """BiLSTM / GRU classifier supporting zero-fill, sentinel (-999) gating, and binary observation masks."""
    def __init__(self, cell: str, in_dim: int, mode: str, hidden: int = 64, num_classes: int = 3):
        super().__init__()
        self.mode = mode  # "zero", "sentinel", "binary_mask"
        self.sentinel_val = -999.0
        if cell == "BiLSTM":
            self.rnn = nn.LSTM(in_dim, hidden, num_layers=1, batch_first=True, bidirectional=True)
            out_dim = hidden * 2
        elif cell == "GRU":
            self.rnn = nn.GRU(in_dim, hidden, num_layers=1, batch_first=True, bidirectional=True)
            out_dim = hidden * 2
        else:
            raise ValueError(cell)
        self.head = nn.Sequential(
            nn.BatchNorm1d(out_dim),
            nn.Linear(out_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "sentinel":
            # Keras Masking(mask_value=-999): skip timesteps where ALL features equal -999 (padding),
            # while passing the literal -999 sentinel token for missing entries inside active visits.
            step_valid = (x != self.sentinel_val).any(dim=-1, keepdim=True).float()
            out, _ = self.rnn(x)
            out = out * step_valid
            last_h = out[:, -1, :]
        else:
            out, _ = self.rnn(x)
            last_h = out[:, -1, :]
        return self.head(last_h)


def build_seq_windows(df_part: pd.DataFrame, task: str = "next_visit"):
    """
    Build sliding windows (T <= 3) over SEQ_COLS = ['entry_age', 'CDGLOBAL', 'MMSE', 'TOTSCORE', 'visit_month'].
    task='next_visit' (matches train_model.py:129-133): sequence of prior visits [max(0, i-3):i] -> DX at visit i (for subject n>=3, i=2..n-1).
    task='current_visit': sequence including current visit [max(0, i-2):i+1] -> DX at visit i (for subject n>=3, i=2..n-1).
    """
    SEQ_COLS = ["entry_age", "CDGLOBAL", "MMSE", "TOTSCORE", "visit_month"]
    seqs_raw, ys, sids, last_dxs = [], [], [], []
    for sid, grp in df_part.groupby("subject_id"):
        grp = grp.sort_values("visit_month").reset_index(drop=True)
        n = len(grp)
        if n < 3:
            continue
        for i in range(2, n):
            if task == "next_visit":
                start = max(0, i - 3)
                sub = grp.iloc[start:i]
                prev_dx = int(grp.iloc[i - 1]["DX_label"])
            else:
                start = max(0, i - 2)
                sub = grp.iloc[start:i + 1]
                prev_dx = int(grp.iloc[i - 1]["DX_label"])
            mat = sub[SEQ_COLS].values.astype(np.float32)  # shape (L<=3, 5), keeps NaN
            seqs_raw.append(mat)
            ys.append(int(grp.iloc[i]["DX_label"]))
            sids.append(sid)
            last_dxs.append(prev_dx)
    return seqs_raw, np.array(ys, dtype=np.int64), np.array(sids), np.array(last_dxs, dtype=np.int64)


def encode_windows(seqs_raw: List[np.ndarray], scaler: MinMaxScaler, strategy: str) -> np.ndarray:
    """
    Pre-pad to T=3 and apply MinMaxScaler fitted strictly on TRAIN observed entries.
    Strategies: 'zero', 'sentinel', 'binary_mask', 'nan_flat' (for CatBoost).
    """
    max_len = 3
    n_f = 5
    if strategy == "nan_flat":
        out = np.full((len(seqs_raw), max_len * n_f), np.nan, dtype=np.float32)
        for idx, mat in enumerate(seqs_raw):
            L = len(mat)
            # right-align into slots (max_len-L .. max_len-1) matching pre-padding
            scaled = (mat - scaler.data_min_) / np.where((scaler.data_max_ - scaler.data_min_) == 0, 1.0, scaler.data_max_ - scaler.data_min_)
            tmp = np.full((max_len, n_f), np.nan, dtype=np.float32)
            tmp[max_len - L:] = scaled
            out[idx] = tmp.reshape(-1)
        return out

    ch = n_f * 2 if strategy == "binary_mask" else n_f
    out = np.zeros((len(seqs_raw), max_len, ch), dtype=np.float32)
    denom = np.where((scaler.data_max_ - scaler.data_min_) == 0, 1.0, scaler.data_max_ - scaler.data_min_)

    for idx, mat in enumerate(seqs_raw):
        L = len(mat)
        obs = (~np.isnan(mat)).astype(np.float32)
        scaled = (np.nan_to_num(mat, nan=0.0) - scaler.data_min_) / denom
        if strategy == "zero":
            out[idx, max_len - L:, :] = np.where(obs == 1.0, scaled, 0.0)
        elif strategy == "sentinel":
            out[idx, :, :] = -999.0
            out[idx, max_len - L:, :] = np.where(obs == 1.0, scaled, -999.0)
        elif strategy == "binary_mask":
            out[idx, max_len - L:, :n_f] = np.where(obs == 1.0, scaled, 0.0)
            out[idx, max_len - L:, n_f:] = obs
    return out


def eval_sequences(cfg: dict, df_train: pd.DataFrame, df_val: pd.DataFrame, df_test: pd.DataFrame, FORBIDDEN: list) -> dict:
    print("\n[4e] Running Sequence Comparison on Identical Splits.json Windows ...")
    seed = cfg["seed"]
    n_boot = cfg["n_bootstrap"]
    n_perm = cfg["n_permutations"]

    SEQ_COLS = ["entry_age", "CDGLOBAL", "MMSE", "TOTSCORE", "visit_month"]
    assert_zero_forbidden(SEQ_COLS, FORBIDDEN, "Sequence benchmark")

    all_seq_rows = []
    for task in ["next_visit", "current_visit"]:
        tr_raw, y_tr, s_tr, _ = build_seq_windows(df_train, task=task)
        va_raw, y_va, s_va, _ = build_seq_windows(df_val, task=task)
        te_raw, y_te, s_te, last_dx_te = build_seq_windows(df_test, task=task)

        # Fit MinMaxScaler strictly on TRAIN observed values
        tr_stack = np.vstack(tr_raw)
        scaler = MinMaxScaler()
        col_mins = np.nanmin(tr_stack, axis=0)
        col_maxs = np.nanmax(tr_stack, axis=0)
        scaler.fit(np.vstack([col_mins, col_maxs]))

        # Compute class weights on TRAIN
        cls_counts = np.bincount(y_tr, minlength=3).astype(np.float32)
        cls_weights = torch.tensor(len(y_tr) / (3.0 * np.maximum(cls_counts, 1.0)), dtype=torch.float32)

        def train_eval_torch(cell: str, strategy: str):
            torch.manual_seed(seed)
            np.random.seed(seed)
            X_tr = encode_windows(tr_raw, scaler, strategy)
            X_va = encode_windows(va_raw, scaler, strategy)
            X_te = encode_windows(te_raw, scaler, strategy)

            tr_dl = DataLoader(TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr)), batch_size=64, shuffle=True,
                               generator=torch.Generator().manual_seed(seed))
            va_x, va_y = torch.tensor(X_va), torch.tensor(y_va)
            te_x = torch.tensor(X_te)

            model = SeqClassifier(cell=cell, in_dim=X_tr.shape[-1], mode=("sentinel" if strategy == "sentinel" else "std"))
            opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
            crit = nn.CrossEntropyLoss(weight=cls_weights)

            best_loss = float("inf")
            best_state = None
            patience = 6
            wait = 0
            for epoch in range(30):
                model.train()
                for bx, by in tr_dl:
                    opt.zero_grad()
                    loss = crit(model(bx), by)
                    loss.backward()
                    opt.step()
                model.eval()
                with torch.no_grad():
                    v_logits = model(va_x)
                    v_loss = float(crit(v_logits, va_y).item())
                if v_loss < best_loss - 1e-4:
                    best_loss = v_loss
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                    wait = 0
                else:
                    wait += 1
                    if wait >= patience:
                        break

            model.load_state_dict(best_state)
            model.eval()
            with torch.no_grad():
                t_logits = model(te_x).numpy()
            t_probs = softmax(t_logits, temperature=1.0)
            return t_probs

        # Run all 4 neural variants
        model_specs = [
            ("BiLSTM_ZeroFill", "BiLSTM", "zero"),
            ("BiLSTM_SentinelMask_neg999", "BiLSTM", "sentinel"),
            ("BiLSTM_BinaryMask", "BiLSTM", "binary_mask"),
            ("GRU_BinaryMask", "GRU", "binary_mask"),
        ]
        preds_map = {}
        probs_map = {}
        for mname, cell, strat in model_specs:
            probs = train_eval_torch(cell, strat)
            probs_map[mname] = probs
            preds_map[mname] = probs.argmax(axis=1)

        # CatBoost (native NaN split routing) on identical flattened windows
        X_cb_tr = encode_windows(tr_raw, scaler, "nan_flat")
        X_cb_va = encode_windows(va_raw, scaler, "nan_flat")
        X_cb_te = encode_windows(te_raw, scaler, "nan_flat")
        cb = CatBoostClassifier(
            iterations=600, depth=6, learning_rate=0.05,
            loss_function="MultiClass", auto_class_weights="Balanced",
            random_seed=seed, verbose=0, early_stopping_rounds=50,
        )
        cb.fit(X_cb_tr, y_tr, eval_set=(X_cb_va, y_va), verbose=False)
        probs_cb = cb.predict_proba(X_cb_te)
        probs_map["CatBoost_NativeNaN"] = probs_cb
        preds_map["CatBoost_NativeNaN"] = probs_cb.argmax(axis=1)

        # Persistence baseline (predict last known DX at t-1)
        pers_probs = np.eye(3)[last_dx_te]
        probs_map["Persistence_prev_DX"] = np.clip(pers_probs, 1e-6, 1.0)
        preds_map["Persistence_prev_DX"] = last_dx_te

        n_win = len(y_te)
        n_sub = int(len(np.unique(s_te)))
        p_cb = preds_map["CatBoost_NativeNaN"]

        for mname in ["BiLSTM_ZeroFill", "BiLSTM_SentinelMask_neg999", "BiLSTM_BinaryMask", "GRU_BinaryMask", "CatBoost_NativeNaN", "Persistence_prev_DX"]:
            pr = preds_map[mname]
            pb = probs_map[mname]
            acc, acc_lo, acc_hi = cluster_bootstrap_ci(
                s_te, lambda idx: accuracy_score(y_te[idx], pr[idx]), n_boot=n_boot, seed=seed,
            )
            mf1, f1_lo, f1_hi = cluster_bootstrap_macro_f1_fast(
                s_te, y_te, pr, n_boot=n_boot, seed=seed,
            )
            ce = float(log_loss(y_te, pb, labels=[0, 1, 2]))
            p_vs_cb = 1.0 if mname == "CatBoost_NativeNaN" else cluster_swap_perm_acc_p(
                s_te, y_te, pr, p_cb, n_perm=n_perm, seed=seed,
            )
            all_seq_rows.append({
                "window_task": task, "model": mname,
                "n_windows": n_win, "n_subjects": n_sub,
                "n_correct": int((pr == y_te).sum()),
                "accuracy_pct": round(acc * 100, 2),
                "acc_ci_lo_pct": round(acc_lo * 100, 2),
                "acc_ci_hi_pct": round(acc_hi * 100, 2),
                "macro_f1_pct": round(mf1 * 100, 2),
                "f1_ci_lo_pct": round(f1_lo * 100, 2),
                "f1_ci_hi_pct": round(f1_hi * 100, 2),
                "cross_entropy_loss": round(ce, 4),
                "p_perm_acc_vs_catboost": round(p_vs_cb, 5),
            })
            print(f"  [{task:<13}] {mname:<27} | {int((pr==y_te).sum())}/{n_win} ({acc*100:.2f}%) | "
                  f"F1={mf1*100:.2f}% | Loss={ce:.4f} | p_vs_CB={p_vs_cb:.4f}")

    pd.DataFrame(all_seq_rows).to_csv(RESULTS_DIR / "sequence_comparison.csv", index=False)
    return {"sequence_rows": all_seq_rows}


# =============================================================================
# MAIN DRIVER
# =============================================================================

def main():
    t0 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PRIVATE_DIR.mkdir(parents=True, exist_ok=True)

    cfg = load_config()
    FEATURE_TIERS, FORBIDDEN, _, _ = import_twin_constants(cfg)
    splits, splits_sha = load_and_verify_splits(cfg)

    df_raw = load_unified_visits(cfg, use_v2=False)
    df_time = get_time_axis_df(df_raw)

    df_train = df_time[df_time["subject_id"].isin(splits["train"])].copy()
    df_val = df_time[df_time["subject_id"].isin(splits["val"])].copy()
    df_test = df_time[df_time["subject_id"].isin(splits["test"])].copy()

    # Assertions: zero subject overlap across time-axis DataFrames
    s_tr = set(df_train["subject_id"].unique())
    s_va = set(df_val["subject_id"].unique())
    s_te = set(df_test["subject_id"].unique())
    assert len(s_tr & s_va) == 0 and len(s_tr & s_te) == 0 and len(s_va & s_te) == 0, "Split leakage detected!"
    print(f"Splits verified cleanly: Train={len(df_train)} ({len(s_tr)} subj), Val={len(df_val)} ({len(s_va)} subj), Test={len(df_test)} ({len(s_te)} subj)")

    # Cohort summary counts (exact verification for Table 1, 2, 3, 11)
    cohort_summary = {
        "raw_total_visits": int(len(df_raw)),
        "raw_total_subjects": int(df_raw["subject_id"].nunique()),
        "time_axis_total_visits": int(len(df_time)),
        "time_axis_total_subjects": int(df_time["subject_id"].nunique()),
        "splits": {
            "train": {"subjects": len(s_tr), "raw_visits": int(df_raw["subject_id"].isin(splits["train"]).sum()), "time_axis_visits": len(df_train)},
            "val": {"subjects": len(s_va), "raw_visits": int(df_raw["subject_id"].isin(splits["val"]).sum()), "time_axis_visits": len(df_val)},
            "test": {"subjects": len(s_te), "raw_visits": int(df_raw["subject_id"].isin(splits["test"]).sum()), "time_axis_visits": len(df_test)},
        },
        "test_dx_counts": {LABEL_NAMES[k]: int((df_test["DX_label"] == k).sum()) for k in [0, 1, 2]},
        "splits_json_sha256": splits_sha,
        "split_manifest_sha256": sha256_file(Path(cfg["paths"]["split_manifestcached_predictions"])),
    }

    seq_only = "--seq-only" in sys.argv
    if seq_only:
        out_e = eval_sequences(cfg, df_train, df_val, df_test, FORBIDDEN)
        summary_path = RESULTS_DIR / "e00_frozen_results.json"
        if summary_path.exists():
            summary = json.load(open(summary_path, "r", encoding="utf-8"))
            summary["sequence_comparison"] = out_e["sequence_rows"]
            summary["meta"]["seq_rerun_runtime_sec"] = round(time.time() - t0, 2)
            with open(summary_path, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)
        print(f"\n[COMPLETE] 01_cohort_freeze --seq-only finished in {time.time() - t0:.2f}s")
        return

    out_a = eval_model_a(cfg, df_train, df_val, df_test, FEATURE_TIERS, FORBIDDEN)
    out_bc = eval_model_b_and_conversion(cfg, df_train, df_val, df_test, FEATURE_TIERS, FORBIDDEN)
    out_d = eval_paired_ablations(cfg, df_train, df_val, df_test, out_a, out_bc["anc_cache"], FEATURE_TIERS, FORBIDDEN)
    out_e = eval_sequences(cfg, df_train, df_val, df_test, FORBIDDEN)

    summary = {
        "meta": {
            "seed": cfg["seed"],
            "n_bootstrap": cfg["n_bootstrap"],
            "n_permutations": cfg["n_permutations"],
            "runtime_sec": round(time.time() - t0, 2),
        },
        "cohort_summary": cohort_summary,
        "model_a_tiers": out_a["tier_rows"],
        "model_a_variants": out_a["variant_rows"],
        "model_b_regression": out_bc["reg_rows"],
        "model_b_delta_weights_audit": out_bc["delta_audit_rows"],
        "model_b_subgroups_history": out_bc["sub_hist_rows"],
        "model_b_coverage": out_bc["cov_rows"],
        "conversion_metrics": out_bc["conv_rows"],
        "conversion_quintiles": out_bc["quint_rows"],
        "paired_ablations": out_d["ablation_rows"],
        "vitals_test_coverage_pct": out_d["df_te_vitals_cov_pct"],
        "sequence_comparison": out_e["sequence_rows"],
    }
    with open(RESULTS_DIR / "e00_frozen_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[COMPLETE] 01_cohort_freeze finished in {summary['meta']['runtime_sec']}s -> {RESULTS_DIR / 'e00_frozen_results.json'}")


if __name__ == "__main__":
    main()
