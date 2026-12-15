"""
02_sequential_evaluation/run.py
====================
Executes all Parts A-F of TASK E00b cleanly on the frozen E00 split (seed=42, B=1000, P=10000).
Does NOT modify paper/. Stores any subject-level outputs strictly in cached_predictions/.
"""

from __future__ import annotations
import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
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
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")

E00B_DIR = Path(__file__).resolve().parent
EXP_DIR = E00B_DIR.parent
E00_RESULTS = EXP_DIR / "01_cohort_freeze" / "results"
RESULTS_DIR = E00B_DIR / "results"
PRIVATE_DIR = EXP_DIR / "cached_predictions"
E00B_WEIGHTS = PRIVATE_DIR / "e00b_weights"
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
    softmax,
)
from 01_cohort_freeze.run import (
    SeqClassifier,
    build_anchors_with_history,
    build_seq_windows,
    cluster_swap_perm_acc_p,
    encode_windows,
)

LABEL_NAMES = ["CN", "MCI", "AD"]


# =============================================================================
# STATISTICAL HELPERS (Fast AUROC, Jonckheere-Terpstra, Holm-Bonferroni)
# =============================================================================

def fast_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact tie-averaged Mann-Whitney AUROC matching sklearn.metrics.roc_auc_score."""
    n1 = int(np.sum(y_true == 1))
    n0 = len(y_true) - n1
    if n1 == 0 or n0 == 0:
        return 0.5
    ranks = stats.rankdata(y_score, method="average")
    u = float(np.sum(ranks[y_true == 1]) - n1 * (n1 + 1) / 2.0)
    return u / (n1 * n0)


def paired_cluster_auroc_diff(
    subject_ids: np.ndarray,
    y_true: np.ndarray,
    probs_base: np.ndarray,
    probs_model: np.ndarray,
    n_boot: int = 1000,
    n_perm: int = 10000,
    seed: int = 42,
) -> dict:
    """Paired cluster bootstrap CI & cluster-swap permutation p-value for delta_AUROC = AUROC(model) - AUROC(base)."""
    assert abs(fast_auroc(y_true, probs_model) - roc_auc_score(y_true, probs_model)) < 1e-10
    obs_delta = fast_auroc(y_true, probs_model) - fast_auroc(y_true, probs_base)

    unique_sids = np.unique(subject_ids)
    n_subs = len(unique_sids)
    sid_to_idx = [np.where(subject_ids == s)[0] for s in unique_sids]
    rng = np.random.default_rng(seed)

    # Cluster bootstrap
    boot_deltas = []
    for _ in range(n_boot):
        draw = rng.integers(0, n_subs, size=n_subs)
        b_idx = np.concatenate([sid_to_idx[i] for i in draw])
        yb = y_true[b_idx]
        if yb.min() == yb.max():
            continue
        boot_deltas.append(fast_auroc(yb, probs_model[b_idx]) - fast_auroc(yb, probs_base[b_idx]))
    lo, hi = np.percentile(boot_deltas, [2.5, 97.5]) if boot_deltas else (obs_delta, obs_delta)

    # Cluster-swap permutation test
    ge_cnt = 0
    for _ in range(n_perm):
        swaps = rng.random(n_subs) < 0.5
        pa = probs_base.copy()
        pb = probs_model.copy()
        for idx, sw in zip(sid_to_idx, swaps):
            if sw:
                pa[idx] = probs_model[idx]
                pb[idx] = probs_base[idx]
        d = fast_auroc(y_true, pb) - fast_auroc(y_true, pa)
        if abs(d) >= abs(obs_delta) - 1e-12:
            ge_cnt += 1
    p_perm = float((ge_cnt + 1) / (n_perm + 1))
    return {
        "delta": float(obs_delta),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "p_perm": p_perm,
    }


def paired_cluster_acc_ci_and_perm(
    subject_ids: np.ndarray,
    y_true: np.ndarray,
    preds_a: np.ndarray,
    preds_b: np.ndarray,
    n_boot: int = 1000,
    n_perm: int = 10000,
    seed: int = 42,
) -> dict:
    """Paired cluster bootstrap CI + permutation p for Accuracy(b) - Accuracy(a)."""
    corr_a = (preds_a == y_true).astype(float)
    corr_b = (preds_b == y_true).astype(float)
    diff_vec = corr_b - corr_a
    obs_delta = float(np.mean(diff_vec))

    unique_sids = np.unique(subject_ids)
    n_subs = len(unique_sids)
    sums = np.zeros(n_subs, dtype=float)
    cnts = np.zeros(n_subs, dtype=float)
    for k, s in enumerate(unique_sids):
        idx = np.where(subject_ids == s)[0]
        sums[k] = diff_vec[idx].sum()
        cnts[k] = len(idx)

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_subs, size=(n_boot, n_subs))
    boot_deltas = sums[draws].sum(axis=1) / cnts[draws].sum(axis=1)
    lo, hi = np.percentile(boot_deltas, [2.5, 97.5])

    p_perm = cluster_swap_perm_acc_p(subject_ids, y_true, preds_a, preds_b, n_perm=n_perm, seed=seed)
    return {
        "delta": obs_delta,
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "p_perm": p_perm,
    }


def jonckheere_terpstra_test(groups: List[np.ndarray]) -> dict:
    """
    Exact Mann-Whitney-sum Jonckheere-Terpstra trend test across ordered groups Q1..Qk
    with tie-corrected normal approximation variance (suitable for binary 0/1 outcomes across quintiles).
    """
    k = len(groups)
    ns = np.array([len(g) for g in groups], dtype=float)
    N = float(np.sum(ns))
    J = 0.0
    for i in range(k - 1):
        gi = groups[i][:, None]
        for j in range(i + 1, k):
            gj = groups[j][None, :]
            J += float(np.sum(gj > gi)) + 0.5 * float(np.sum(gj == gi))

    E_J = (N ** 2 - np.sum(ns ** 2)) / 4.0
    # Tie correction
    all_vals = np.concatenate(groups)
    _, t_counts = np.unique(all_vals, return_counts=True)
    t = t_counts.astype(float)

    term1 = N * (N - 1.0) * (2.0 * N + 5.0) - np.sum(ns * (ns - 1.0) * (2.0 * ns + 5.0)) - np.sum(t * (t - 1.0) * (2.0 * t + 5.0))
    term2 = np.sum(ns * (ns - 1.0) * (ns - 2.0)) * np.sum(t * (t - 1.0) * (t - 2.0)) / (9.0 * N * (N - 1.0) * (N - 2.0)) if N > 2 else 0.0
    term3 = np.sum(ns * (ns - 1.0)) * np.sum(t * (t - 1.0)) / (2.0 * N * (N - 1.0)) if N > 1 else 0.0
    var_J = term1 / 72.0 + term2 + term3

    z = (J - E_J) / math.sqrt(max(var_J, 1e-12))
    p_two = float(2.0 * stats.norm.sf(abs(z)))
    p_inc = float(stats.norm.sf(z))
    return {"J": round(J, 1), "E_J": round(E_J, 1), "z": round(z, 4), "p_two": p_two, "p_one_increasing": p_inc}


def holm_bonferroni(p_vals: List[float]) -> List[float]:
    m = len(p_vals)
    order = np.argsort(p_vals)
    adj = np.empty(m, dtype=float)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p_vals[idx])
        prev = max(prev, val)
        adj[idx] = prev
    return [float(x) for x in adj]


# =============================================================================
# PART A: CONVERSION LABEL AUDIT
# =============================================================================

def run_part_a(cfg: dict, df_train: pd.DataFrame, df_val: pd.DataFrame, df_test: pd.DataFrame,
               FEATURE_TIERS: dict, FORBIDDEN: list) -> dict:
    print("\n[Part A] Conversion Label Audit (3 definitions x 3 horizons) ...")
    seed = cfg["seed"]
    n_boot = cfg["n_bootstrap"]
    n_perm = cfg["n_permutations"]
    weights_dir = Path(cfg["paths"]["weights_dir"])
    t2b_cols = [c if c != "MMSCORE" else "MMSE" for c in FEATURE_TIERS["T2b"]]
    feat_cols = [f"feat_{c}" for c in t2b_cols]
    assert_zero_forbidden(t2b_cols, FORBIDDEN, "Part A conversion")

    conv_summary_rows = []
    quintile_rows = []
    trend_rows = []
    paired_base_rows = []
    nonmono_12m_detail = {}

    for h in cfg["horizons_months"]:
        anc_tr = build_anchors_with_history(df_train, h, t2b_cols, cfg["horizon_tolerance_months"])
        anc_va = build_anchors_with_history(df_val, h, t2b_cols, cfg["horizon_tolerance_months"])
        anc_te = build_anchors_with_history(df_test, h, t2b_cols, cfg["horizon_tolerance_months"])

        # Base CN+MCI cohort matching E00 exp10 exact test rows
        tr_nd = anc_tr[anc_tr["anchor_dx"] < 3].dropna(subset=["anchor_dx", "anchor_MMSE", "converted"]).copy()
        va_nd = anc_va[anc_va["anchor_dx"] < 3].dropna(subset=["anchor_dx", "anchor_MMSE", "converted"]).copy()
        te_nd = anc_te[anc_te["anchor_dx"] < 3].dropna(subset=["anchor_dx", "anchor_MMSE", "converted"]).copy().reset_index(drop=True)

        # Target flags
        tr_nd["target_any"] = tr_nd["converted"].astype(int)
        va_nd["target_any"] = va_nd["converted"].astype(int)
        te_nd["target_any"] = te_nd["converted"].astype(int)

        tr_nd["target_ad"] = (tr_nd["future_dx"] == 3).astype(int)
        va_nd["target_ad"] = (va_nd["future_dx"] == 3).astype(int)
        te_nd["target_ad"] = (te_nd["future_dx"] == 3).astype(int)

        # Load frozen exp10 model for (i)
        clf_any = CatBoostClassifier()
        clf_any.load_model(str(weights_dir / f"progression_gbm_conv_{h}m.cbm"))
        assert_zero_forbidden(clf_any.feature_names_, FORBIDDEN, f"conv_{h}m")

        # Train (ii) AD-only on CN+MCI with identical exp10 hyperparameters
        clf_ad_all = CatBoostClassifier(
            iterations=400, depth=5, learning_rate=0.05,
            loss_function="Logloss", random_seed=seed, verbose=0, early_stopping_rounds=40,
        )
        clf_ad_all.fit(tr_nd[feat_cols].astype(float), tr_nd["target_ad"].values,
                       eval_set=(va_nd[feat_cols].astype(float), va_nd["target_ad"].values), verbose=False)
        clf_ad_all.save_model(str(E00B_WEIGHTS / f"conv_ad_only_cn_mci_{h}m.cbm"))

        # Train (iii) AD-only on MCI anchors only (anchor_dx == 2)
        tr_mci = tr_nd[tr_nd["anchor_dx"] == 2].copy()
        va_mci = va_nd[va_nd["anchor_dx"] == 2].copy()
        te_mci = te_nd[te_nd["anchor_dx"] == 2].copy().reset_index(drop=True)
        clf_ad_mci = CatBoostClassifier(
            iterations=400, depth=5, learning_rate=0.05,
            loss_function="Logloss", random_seed=seed, verbose=0, early_stopping_rounds=40,
        )
        clf_ad_mci.fit(tr_mci[feat_cols].astype(float), tr_mci["target_ad"].values,
                       eval_set=(va_mci[feat_cols].astype(float), va_mci["target_ad"].values), verbose=False)
        clf_ad_mci.save_model(str(E00B_WEIGHTS / f"conv_ad_only_mci_{h}m.cbm"))

        specs = [
            ("i_any_worsening_CN_MCI", tr_nd, te_nd, "target_any", clf_any, clf_any.feature_names_),
            ("ii_AD_only_CN_MCI", tr_nd, te_nd, "target_ad", clf_ad_all, feat_cols),
            ("iii_AD_only_MCI_only", tr_mci, te_mci, "target_ad", clf_ad_mci, feat_cols),
        ]

        for def_name, tr_df, te_df, y_col, model_obj, f_names in specs:
            y_t = te_df[y_col].values.astype(int)
            s_t = te_df["subject_id"].values
            probs = model_obj.predict_proba(te_df[f_names].astype(float))[:, 1]

            auc_pt, auc_lo, auc_hi = cluster_bootstrap_ci(
                s_t, lambda idx, y=y_t, p=probs: fast_auroc(y[idx], p[idx]),
                n_boot=n_boot, seed=seed, min_classes_arr=y_t,
            )
            pr_auc = compute_pr_auc(y_t, probs)
            cal = compute_binary_calibration(y_t, probs, n_bins=5)

            conv_summary_rows.append({
                "definition": def_name, "horizon_m": h,
                "n_anchors": len(te_df), "n_events": int(y_t.sum()),
                "n_subjects": int(te_df["subject_id"].nunique()),
                "event_rate_pct": round(float(y_t.mean() * 100), 2),
                "auroc": round(auc_pt, 4), "ci_lo": round(auc_lo, 4), "ci_hi": round(auc_hi, 4),
                "pr_auc": round(pr_auc, 4),
                "brier": round(cal["brier"], 4), "bss": round(cal["bss"], 4), "ece": round(cal["ece"], 4),
            })

            # Quintiles & Trend Tests (rank(method="first") handles tied predicted probabilities cleanly into 5 equal bins)
            n_unique = int(len(np.unique(np.round(probs, 8))))
            q_labels = pd.qcut(pd.Series(probs).rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).to_numpy()
            q_groups = []
            q_rates = []
            for q in [1, 2, 3, 4, 5]:
                m_q = q_labels == q
                cnt = int(m_q.sum())
                ev = int(y_t[m_q].sum())
                rate = 100.0 * ev / max(1, cnt)
                q_groups.append(y_t[m_q])
                q_rates.append(rate)

                cn_cnt = int((te_df.loc[m_q, "anchor_dx"] == 1).sum())
                mci_cnt = int((te_df.loc[m_q, "anchor_dx"] == 2).sum())
                cn_ev = int(((te_df.loc[m_q, "anchor_dx"] == 1) & (te_df.loc[m_q, y_col] == 1)).sum())
                mci_ev = int(((te_df.loc[m_q, "anchor_dx"] == 2) & (te_df.loc[m_q, y_col] == 1)).sum())

                quintile_rows.append({
                    "definition": def_name, "horizon_m": h, "quintile": f"Q{q}",
                    "pred_range": f"[{probs[m_q].min():.4f}, {probs[m_q].max():.4f}]",
                    "n_anchors": cnt, "n_events": ev, "observed_rate_pct": round(rate, 2),
                    "mean_pred_prob": round(float(probs[m_q].mean()), 4),
                    "n_CN": cn_cnt, "ev_CN": cn_ev, "n_MCI": mci_cnt, "ev_MCI": mci_ev,
                })

            jt = jonckheere_terpstra_test(q_groups)
            sp_q = stats.spearmanr(q_labels, y_t)
            sp_raw = stats.spearmanr(probs, y_t)
            trend_rows.append({
                "definition": def_name, "horizon_m": h,
                "n_unique_probs": n_unique,
                "tie_pct": round(100.0 * (1.0 - n_unique / len(probs)), 2),
                "q_rates_pct": " -> ".join(f"{r:.2f}" for r in q_rates),
                "spearman_quintile_rho": round(float(sp_q.statistic), 4),
                "spearman_quintile_p": float(sp_q.pvalue),
                "spearman_raw_rho": round(float(sp_raw.statistic), 4),
                "jt_J": jt["J"], "jt_z": jt["z"], "jt_p_two": jt["p_two"], "jt_p_inc": jt["p_one_increasing"],
            })

            if def_name == "i_any_worsening_CN_MCI" and h == 12:
                # Diagnose exact Q2 (5.24%) > Q3 (2.83%) non-monotonicity!
                val_counts = pd.Series(np.round(probs, 6)).value_counts()
                top_ties = {str(k): int(v) for k, v in val_counts.head(8).items()}
                q_detail = [r for r in quintile_rows if r["definition"] == def_name and r["horizon_m"] == 12]
                nonmono_12m_detail = {
                    "n_total": len(probs), "n_unique_probs": n_unique,
                    "top_tied_probabilities": top_ties,
                    "quintiles": q_detail,
                }

            # Paired baselines: (a) Stage+MMSE LogReg and (b) Stage-only LogReg
            lr_sm = LogisticRegression(random_state=seed)
            lr_sm.fit(tr_df[["anchor_dx", "anchor_MMSE"]], tr_df[y_col].values)
            p_sm = lr_sm.predict_proba(te_df[["anchor_dx", "anchor_MMSE"]])[:, 1]
            res_sm = paired_cluster_auroc_diff(s_t, y_t, p_sm, probs, n_boot=n_boot, n_perm=n_perm, seed=seed)

            if tr_df["anchor_dx"].nunique() > 1:
                lr_st = LogisticRegression(random_state=seed)
                lr_st.fit(tr_df[["anchor_dx"]], tr_df[y_col].values)
                p_st = lr_st.predict_proba(te_df[["anchor_dx"]])[:, 1]
            else:
                # Constant MCI anchor stage: constant score -> AUROC = 0.5000
                p_st = np.full(len(te_df), float(tr_df[y_col].mean()))
            res_st = paired_cluster_auroc_diff(s_t, y_t, p_st, probs, n_boot=n_boot, n_perm=n_perm, seed=seed)

            for b_label, p_b, res_b in [
                ("Stage+MMSE_LogReg", p_sm, res_sm),
                ("Stage_only_LogReg", p_st, res_st),
            ]:
                paired_base_rows.append({
                    "definition": def_name, "horizon_m": h, "baseline": b_label,
                    "n_anchors": len(te_df), "n_events": int(y_t.sum()), "n_subjects": int(te_df["subject_id"].nunique()),
                    "model_auroc": round(auc_pt, 4), "baseline_auroc": round(fast_auroc(y_t, p_b), 4),
                    "delta_auroc": round(res_b["delta"], 4), "ci_lo": round(res_b["ci_lo"], 4),
                    "ci_hi": round(res_b["ci_hi"], 4), "p_perm": round(res_b["p_perm"], 5),
                })

            print(f"  {def_name:<24} @{h:2d}m | N={len(te_df):4d} (ev={int(y_t.sum()):3d}) | "
                  f"AUROC={auc_pt:.4f} [{auc_lo:.4f},{auc_hi:.4f}] | PR={pr_auc:.4f} | "
                  f"d_vs_StageMMSE={res_sm['delta']:+.4f} (p={res_sm['p_perm']:.4f})")

    pd.DataFrame(conv_summary_rows).to_csv(RESULTS_DIR / "conversion_label_audit.csv", index=False)
    pd.DataFrame(quintile_rows).to_csv(RESULTS_DIR / "conversion_label_quintiles.csv", index=False)
    pd.DataFrame(trend_rows).to_csv(RESULTS_DIR / "conversion_trend_tests.csv", index=False)
    pd.DataFrame(paired_base_rows).to_csv(RESULTS_DIR / "conversion_paired_baselines.csv", index=False)

    return {
        "summary": conv_summary_rows,
        "quintiles": quintile_rows,
        "trends": trend_rows,
        "paired_baselines": paired_base_rows,
        "nonmono_12m_detail": nonmono_12m_detail,
    }


# =============================================================================
# PART B: VALIDATION-ONLY MODEL SELECTION (NO TEST EVALUATION FOR NON-FROZEN)
# =============================================================================

def run_part_b_val_only(cfg: dict, df_val: pd.DataFrame, FEATURE_TIERS: dict, FORBIDDEN: list) -> dict:
    print("\n[Part B] Validation-ONLY Selection (stager_model vs v2; exp10 vs progression_gbm_delta) ...")
    weights_dir = Path(cfg["paths"]["weights_dir"])
    seed = cfg["seed"]
    n_boot = cfg["n_bootstrap"]
    val_rows = []

    # 1. Stager comparison STRICTLY on df_val (T2b, T4)
    y_val = df_val["DX_label"].values
    sids_val = df_val["subject_id"].values
    n_v = len(df_val)
    n_s = int(df_val["subject_id"].nunique())

    m_v1 = CatBoostClassifier()
    m_v1.load_model(str(weights_dir / "stager_model.cbm"))
    meta_v1 = json.load(open(weights_dir / "stager_meta.json", "r", encoding="utf-8"))
    assert_zero_forbidden(meta_v1["feature_list"], FORBIDDEN, "Part B v1")
    T_v1 = float(meta_v1["temperature"])

    m_v2 = CatBoostClassifier()
    m_v2.load_model(str(weights_dir / "stager_model_v2.cbm"))
    meta_v2 = json.load(open(weights_dir / "stager_meta_v2.json", "r", encoding="utf-8"))
    assert_zero_forbidden(meta_v2["feature_list"], FORBIDDEN, "Part B v2")
    T_v2 = float(meta_v2.get("temperature", 1.0))

    for tier in ["T2b", "T4"]:
        allowed = set(FEATURE_TIERS[tier])
        for m_name, m_obj, f_list, T in [
            ("stager_model (E00 thesis, 31 feat)", m_v1, meta_v1["feature_list"], T_v1),
            ("stager_model_v2 (HISS v2, 17 feat)", m_v2, meta_v2["feature_list"], T_v2),
        ]:
            X_v = pd.DataFrame({c: (df_val[c] if c in df_val.columns and c in allowed else np.nan) for c in f_list}).astype(float)
            probs = softmax(m_obj.predict(X_v, prediction_type="RawFormulaVal"), temperature=T)
            preds = probs.argmax(axis=1)
            acc = float(accuracy_score(y_val, preds))
            bacc = float(balanced_accuracy_score(y_val, preds))
            mf1, lo, hi = cluster_bootstrap_macro_f1_fast(sids_val, y_val, preds, n_boot=n_boot, seed=seed)
            ece = compute_multiclass_ece(probs, y_val, n_bins=cfg["n_ece_bins"])
            val_rows.append({
                "task": f"Staging_{tier}", "candidate": m_name, "split": "VAL_ONLY",
                "n_units": n_v, "n_subjects": n_s, "metric": "Macro-F1",
                "value": round(mf1, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
                "aux_acc_or_pers": round(acc, 4), "aux_balacc_or_ece": f"BalAcc={bacc:.4f}, ECE={ece:.4f}",
            })
            print(f"  VAL {tier} | {m_name:<35} | MacroF1={mf1:.4f} [{lo:.4f},{hi:.4f}] | Acc={acc:.4f} | ECE={ece:.4f}")

    # 2. Regression comparison STRICTLY on anc_va (MMSE 6/12/24m)
    t2b_cols = [c if c != "MMSCORE" else "MMSE" for c in FEATURE_TIERS["T2b"]]
    for h in cfg["horizons_months"]:
        anc_va = build_anchors_with_history(df_val, h, t2b_cols, cfg["horizon_tolerance_months"])
        valid_va = anc_va.dropna(subset=["future_MMSE", "anchor_MMSE"]).copy().reset_index(drop=True)
        y_va = valid_va["future_MMSE"].values.astype(float)
        anc_m = valid_va["anchor_MMSE"].values.astype(float)
        s_va = valid_va["subject_id"].values

        g_lvl = CatBoostRegressor()
        g_lvl.load_model(str(weights_dir / f"progression_gbm_MMSE_{h}m.cbm"))
        p_lvl = g_lvl.predict(valid_va[g_lvl.feature_names_].astype(float))
        err_lvl = np.abs(y_va - p_lvl)
        mae_lvl, lo_l, hi_l = cluster_bootstrap_mae_fast(s_va, err_lvl, n_boot=n_boot, seed=seed)

        g_dlt = CatBoostRegressor()
        g_dlt.load_model(str(weights_dir / f"progression_gbm_delta_MMSE_{h}m.cbm"))
        p_dlt = anc_m + g_dlt.predict(valid_va[g_dlt.feature_names_].astype(float))
        err_dlt = np.abs(y_va - p_dlt)
        mae_dlt, lo_d, hi_d = cluster_bootstrap_mae_fast(s_va, err_dlt, n_boot=n_boot, seed=seed)

        mae_pers = float(mean_absolute_error(y_va, anc_m))

        for c_name, mae_v, lo_v, hi_v in [
            ("exp10 level CatBoost (progression_gbm_MMSE)", mae_lvl, lo_l, hi_l),
            ("v2 delta CatBoost (progression_gbm_delta_MMSE)", mae_dlt, lo_d, hi_d),
        ]:
            val_rows.append({
                "task": f"Forecast_MMSE_{h}m", "candidate": c_name, "split": "VAL_ONLY",
                "n_units": len(valid_va), "n_subjects": int(valid_va["subject_id"].nunique()), "metric": "MAE",
                "value": round(mae_v, 4), "ci_lo": round(lo_v, 4), "ci_hi": round(hi_v, 4),
                "aux_acc_or_pers": round(mae_pers, 4), "aux_balacc_or_ece": f"PersMAE={mae_pers:.4f}",
            })
            print(f"  VAL MMSE@{h:2d}m | {c_name:<48} | MAE={mae_v:.4f} [{lo_v:.4f},{hi_v:.4f}] (Pers={mae_pers:.4f})")

    pd.DataFrame(val_rows).to_csv(RESULTS_DIR / "validation_selection.csv", index=False)
    return {"val_rows": val_rows}


# =============================================================================
# PART C: TIER-SPECIFIC STAGING MODELS (T1..T4)
# =============================================================================

def fit_val_temperature(logits_val: np.ndarray, y_val: np.ndarray) -> float:
    def nll(T: float) -> float:
        p = softmax(logits_val, temperature=T)
        p = np.clip(p, 1e-7, 1.0)
        return -float(np.mean(np.log(p[np.arange(len(y_val)), y_val.astype(int)])))
    res = minimize_scalar(nll, bounds=(0.1, 10.0), method="bounded")
    return float(res.x)


def run_part_c_tier_specific(cfg: dict, df_all: pd.DataFrame, splits: dict,
                             FEATURE_TIERS: dict, FORBIDDEN: list) -> dict:
    print("\n[Part C] Tier-Specific CatBoost Staging Models (T1..T4, val-fitted temperature) ...")
    seed = cfg["seed"]
    n_boot = cfg["n_bootstrap"]
    repo_root = Path(cfg["paths"]["repo_root"])

    # Exact sample_weight as TwinStager._load_data()
    vc = df_all.groupby("subject_id")["visit_month"].count().rename("n_visits_subject")
    df_w = df_all.merge(vc, on="subject_id", how="left")
    df_w["sample_weight"] = 1.0 / df_w["n_visits_subject"].clip(lower=1)

    tr = df_w[df_w["subject_id"].isin(splits["train"])].copy()
    va = df_w[df_w["subject_id"].isin(splits["val"])].copy()
    te = df_w[df_w["subject_id"].isin(splits["test"])].copy()

    y_tr = tr["DX_label"].values
    w_tr = tr["sample_weight"].values
    y_va = va["DX_label"].values
    y_te = te["DX_label"].values
    sids_te = te["subject_id"].values

    e00_tiers_df = pd.read_csv(E00_RESULTS / "model_a_tiers.csv").set_index("tier")
    rows = []

    for tier in ["T1", "T1b", "T2a", "T2b", "T3", "T4"]:
        f_cols = [c if c != "MMSCORE" else "MMSE" for c in FEATURE_TIERS[tier]]
        assert_zero_forbidden(f_cols, FORBIDDEN, f"Part C tier {tier}")
        for c in f_cols:
            for dsub in (tr, va, te):
                if c not in dsub.columns:
                    dsub[c] = np.nan

        existing = None
        if tier == "T1":
            cand = repo_root / "research_paper/validation/stager_T1.cbm"
            if cand.exists():
                existing = cand
        elif tier == "T1b":
            cand = repo_root / "research_paper/validation/stager_T1b.cbm"
            if cand.exists():
                existing = cand

        clf = CatBoostClassifier()
        if existing is not None:
            clf.load_model(str(existing))
            source_note = f"reused:{existing.name}"
        else:
            clf = CatBoostClassifier(
                iterations=600, depth=6, learning_rate=0.05,
                loss_function="MultiClass", eval_metric="Accuracy",
                class_weights=[1.0, 1.5, 2.0], random_seed=seed,
                verbose=0, early_stopping_rounds=50, use_best_model=True,
            )
            clf.fit(Pool(tr[f_cols].astype(float), label=y_tr, weight=w_tr),
                    eval_set=Pool(va[f_cols].astype(float), label=y_va), verbose=False)
            out_w = E00B_WEIGHTS / f"stager_tier_specific_{tier}.cbm"
            clf.save_model(str(out_w))
            source_note = f"trained:{out_w.name}"

        logits_va = clf.predict(va[f_cols].astype(float), prediction_type="RawFormulaVal")
        T_tier = fit_val_temperature(logits_va, y_va)

        logits_te = clf.predict(te[f_cols].astype(float), prediction_type="RawFormulaVal")
        probs_te = softmax(logits_te, temperature=T_tier)
        preds_te = probs_te.argmax(axis=1)

        acc = float(accuracy_score(y_te, preds_te))
        bacc = float(balanced_accuracy_score(y_te, preds_te))
        mf1, lo, hi = cluster_bootstrap_macro_f1_fast(sids_te, y_te, preds_te, n_boot=n_boot, seed=seed)
        ece = compute_multiclass_ece(probs_te, y_te, n_bins=cfg["n_ece_bins"])
        cm = confusion_matrix(y_te, preds_te, labels=[0, 1, 2])
        cr = classification_report(y_te, preds_te, labels=[0, 1, 2], target_names=LABEL_NAMES, zero_division=0, output_dict=True)

        u_row = e00_tiers_df.loc[tier]
        rows.append({
            "tier": tier, "n_features": len(f_cols), "model_source": source_note,
            "val_temperature": round(T_tier, 4),
            "n_visits": len(te), "n_subjects": int(te["subject_id"].nunique()),
            "tier_specific_acc": round(acc, 4),
            "tier_specific_bal_acc": round(bacc, 4),
            "tier_specific_macro_f1": round(mf1, 4),
            "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
            "rec_CN": round(float(cr["CN"]["recall"]), 4),
            "rec_MCI": round(float(cr["MCI"]["recall"]), 4),
            "rec_AD": round(float(cr["AD"]["recall"]), 4),
            "tier_specific_ece": round(ece, 4),
            "cm_CN_CN": int(cm[0, 0]), "cm_CN_MCI": int(cm[0, 1]), "cm_CN_AD": int(cm[0, 2]),
            "cm_MCI_CN": int(cm[1, 0]), "cm_MCI_MCI": int(cm[1, 1]), "cm_MCI_AD": int(cm[1, 2]),
            "cm_AD_CN": int(cm[2, 0]), "cm_AD_MCI": int(cm[2, 1]), "cm_AD_AD": int(cm[2, 2]),
            "unified_masked_acc": float(u_row["accuracy"]),
            "unified_masked_macro_f1": float(u_row["macro_f1"]),
            "unified_masked_ece": float(u_row["ece"]),
            "delta_f1_specific_minus_unified": round(mf1 - float(u_row["macro_f1"]), 4),
        })
        print(f"  {tier:<4} ({source_note:<26}) | T={T_tier:.4f} | Specific F1={mf1:.4f} [{lo:.4f},{hi:.4f}] (Acc={acc:.4f}, ECE={ece:.4f}) "
              f"vs Unified={float(u_row['macro_f1']):.4f}")

    pd.DataFrame(rows).to_csv(RESULTS_DIR / "tier_specific_vs_unified.csv", index=False)
    return {"tier_specific_rows": rows}


# =============================================================================
# PART D & E: MULTIPLICITY (HOLM-BONFERRONI) + EXTRA SEQUENCE PAIRED TESTS
# =============================================================================

def run_part_e_sequences(cfg: dict, df_train: pd.DataFrame, df_val: pd.DataFrame, df_test: pd.DataFrame, FORBIDDEN: list) -> dict:
    print("\n[Part E] Extra Paired Tests on Identical Sequence Windows (seed=42) ...")
    seed = cfg["seed"]
    n_boot = cfg["n_bootstrap"]
    n_perm = cfg["n_permutations"]
    SEQ_COLS = ["entry_age", "CDGLOBAL", "MMSE", "TOTSCORE", "visit_month"]
    assert_zero_forbidden(SEQ_COLS, FORBIDDEN, "Part E sequences")

    extra_rows = []
    for task in ["next_visit", "current_visit"]:
        tr_raw, y_tr, _, _ = build_seq_windows(df_train, task=task)
        va_raw, y_va, _, _ = build_seq_windows(df_val, task=task)
        te_raw, y_te, s_te, last_dx_te = build_seq_windows(df_test, task=task)

        tr_stack = np.vstack(tr_raw)
        scaler = MinMaxScaler()
        scaler.fit(np.vstack([np.nanmin(tr_stack, axis=0), np.nanmax(tr_stack, axis=0)]))
        cls_counts = np.bincount(y_tr, minlength=3).astype(np.float32)
        cls_weights = torch.tensor(len(y_tr) / (3.0 * np.maximum(cls_counts, 1.0)), dtype=torch.float32)

        def train_torch_preds(cell: str, strategy: str) -> np.ndarray:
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
            best_loss, best_state, wait = float("inf"), None, 0
            for _ in range(30):
                model.train()
                for bx, by in tr_dl:
                    opt.zero_grad()
                    crit(model(bx), by).backward()
                    opt.step()
                model.eval()
                with torch.no_grad():
                    v_loss = float(crit(model(va_x), va_y).item())
                if v_loss < best_loss - 1e-4:
                    best_loss = v_loss
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                    wait = 0
                else:
                    wait += 1
                    if wait >= 6:
                        break
            model.load_state_dict(best_state)
            model.eval()
            with torch.no_grad():
                return model(te_x).numpy().argmax(axis=1)

        preds = {
            "BiLSTM_ZeroFill": train_torch_preds("BiLSTM", "zero"),
            "BiLSTM_SentinelMask_neg999": train_torch_preds("BiLSTM", "sentinel"),
            "BiLSTM_BinaryMask": train_torch_preds("BiLSTM", "binary_mask"),
        }
        cb = CatBoostClassifier(
            iterations=600, depth=6, learning_rate=0.05, loss_function="MultiClass",
            auto_class_weights="Balanced", random_seed=seed, verbose=0, early_stopping_rounds=50,
        )
        cb.fit(encode_windows(tr_raw, scaler, "nan_flat"), y_tr,
               eval_set=(encode_windows(va_raw, scaler, "nan_flat"), y_va), verbose=False)
        preds["CatBoost_NativeNaN"] = cb.predict_proba(encode_windows(te_raw, scaler, "nan_flat")).argmax(axis=1)
        preds["Persistence_prev_DX"] = last_dx_te

        # Save test predictions strictly in cached_predictions/
        pd.DataFrame({
            "subject_id": s_te, "y_true": y_te, **{f"pred_{k}": v for k, v in preds.items()}
        }).to_csv(PRIVATE_DIR / f"e00b_seq_{task}_preds.csv", index=False)

        contrasts = [
            ("BinaryMask BiLSTM vs ZeroFill BiLSTM", "BiLSTM_ZeroFill", "BiLSTM_BinaryMask"),
            ("BinaryMask BiLSTM vs Sentinel BiLSTM", "BiLSTM_SentinelMask_neg999", "BiLSTM_BinaryMask"),
            ("CatBoost vs ZeroFill BiLSTM", "BiLSTM_ZeroFill", "CatBoost_NativeNaN"),
            ("CatBoost vs Sentinel BiLSTM", "BiLSTM_SentinelMask_neg999", "CatBoost_NativeNaN"),
            ("Persistence vs CatBoost", "CatBoost_NativeNaN", "Persistence_prev_DX"),
        ]
        task_rows = []
        for label, m_a, m_b in contrasts:
            res = paired_cluster_acc_ci_and_perm(s_te, y_te, preds[m_a], preds[m_b], n_boot=n_boot, n_perm=n_perm, seed=seed)
            ci_sig = not (res["ci_lo"] <= 0.0 <= res["ci_hi"])
            p_sig = res["p_perm"] < 0.05
            task_rows.append({
                "window_task": task, "contrast": label,
                "n_windows": len(y_te), "n_subjects": int(len(np.unique(s_te))),
                "acc_a_pct": round(float(accuracy_score(y_te, preds[m_a]) * 100), 2),
                "acc_b_pct": round(float(accuracy_score(y_te, preds[m_b]) * 100), 2),
                "delta_acc_pct": round(res["delta"] * 100, 2),
                "ci_lo_pct": round(res["ci_lo"] * 100, 2),
                "ci_hi_pct": round(res["ci_hi"] * 100, 2),
                "p_perm": round(res["p_perm"], 5),
                "ci_vs_p_disagree": bool(ci_sig != p_sig),
            })
        holmed = holm_bonferroni([r["p_perm"] for r in task_rows])
        for r, hp in zip(task_rows, holmed):
            r["holm_p"] = round(hp, 5)
            r["holm_sig_p05"] = bool(hp < 0.05)
            print(f"  [{task:<13}] {r['contrast']:<38} | dAcc={r['delta_acc_pct']:+.2f}% [{r['ci_lo_pct']:+.2f},{r['ci_hi_pct']:+.2f}] | "
                  f"p={r['p_perm']:.4f} | holm={r['holm_p']:.4f} | disagree={r['ci_vs_p_disagree']}")
        extra_rows.extend(task_rows)

    pd.DataFrame(extra_rows).to_csv(RESULTS_DIR / "sequence_paired_contrasts.csv", index=False)
    return {"sequence_paired_contrasts": extra_rows}


def run_part_d_multiplicity(cfg: dict, part_a: dict, part_e: dict) -> dict:
    print("\n[Part D] Computing Holm-Bonferroni Multiplicity & CI-vs-p Consistency across E00 families ...")
    e00 = json.load(open(E00_RESULTS / "e00_frozen_results.json", "r", encoding="utf-8"))
    mult_rows = []

    def add_family(fam_name: str, items: List[dict]):
        holmed = holm_bonferroni([it["p_perm"] for it in items])
        for it, hp in zip(items, holmed):
            ci_sig = not (it["ci_lo"] <= 0.0 <= it["ci_hi"])
            raw_sig = it["p_perm"] < 0.05
            holm_sig = hp < 0.05
            row = {
                "family": fam_name, "contrast": it["contrast"], "metric": it["metric"],
                "n_units": it["n_units"], "n_subjects": it["n_subjects"],
                "delta": round(it["delta"], 4), "ci_lo": round(it["ci_lo"], 4), "ci_hi": round(it["ci_hi"], 4),
                "p_perm": round(it["p_perm"], 5), "holm_p": round(hp, 5),
                "ci_sig_p05": ci_sig, "perm_sig_p05": raw_sig, "holm_sig_p05": holm_sig,
                "disagree_ci_vs_perm": bool(ci_sig != raw_sig),
                "disagree_ci_vs_holm": bool(ci_sig != holm_sig),
            }
            mult_rows.append(row)
            if row["disagree_ci_vs_perm"] or row["disagree_ci_vs_holm"]:
                print(f"  [FLAG DISAGREEMENT] {fam_name} | {it['contrast']} | delta={row['delta']:+.4f} "
                      f"[{row['ci_lo']:.4f},{row['ci_hi']:.4f}] | p={row['p_perm']:.4f} | holm={row['holm_p']:.4f}")

    # Family 1: E00 Staging modality ablations
    add_family("E00_staging_ablations", [
        {
            "contrast": r["contrast"], "metric": r["metric"], "n_units": r["n_visits"], "n_subjects": r["n_subjects"],
            "delta": r["delta"], "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"], "p_perm": r["p_perm"],
        }
        for r in e00["paired_ablations"] if r["contrast"].startswith("Staging:")
    ])

    # Family 2: E00 12m MMSE Forecast modality ablations
    add_family("E00_forecast_ablations", [
        {
            "contrast": r["contrast"], "metric": r["metric"], "n_units": r["n_visits"], "n_subjects": r["n_subjects"],
            "delta": r["delta"], "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"], "p_perm": r["p_perm"],
        }
        for r in e00["paired_ablations"] if r["contrast"].startswith("Forecast")
    ])

    # Family 3: E00 Model B vs Persistence across all 9 target x horizon pairs
    add_family("E00_model_b_vs_persistence", [
        {
            "contrast": f"{r['target']}@{r['horizon_m']}m vs Persistence", "metric": "delta_MAE",
            "n_units": r["n_anchors"], "n_subjects": r["n_subjects"],
            "delta": r["delta_vs_pers"], "ci_lo": r["delta_vs_pers_lo"], "ci_hi": r["delta_vs_pers_hi"],
            "p_perm": r["p_perm_vs_pers"],
        }
        for r in e00["model_b_regression"]
    ])

    # Family 4: Conversion vs Baselines (from Part A)
    add_family("E00b_conversion_vs_baselines", [
        {
            "contrast": f"{r['definition']}@{r['horizon_m']}m vs {r['baseline']}", "metric": "delta_AUROC",
            "n_units": r["n_anchors"], "n_subjects": r["n_subjects"],
            "delta": r["delta_auroc"], "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"], "p_perm": r["p_perm"],
        }
        for r in part_a["paired_baselines"]
    ])

    # Family 5 & 6: Extra Sequence paired comparisons (already Holm-adjusted per task)
    for task in ["next_visit", "current_visit"]:
        add_family(f"E00b_seq_{task}", [
            {
                "contrast": r["contrast"], "metric": "delta_Acc_pct",
                "n_units": r["n_windows"], "n_subjects": r["n_subjects"],
                "delta": r["delta_acc_pct"], "ci_lo": r["ci_lo_pct"], "ci_hi": r["ci_hi_pct"], "p_perm": r["p_perm"],
            }
            for r in part_e["sequence_paired_contrasts"] if r["window_task"] == task
        ])

    pd.DataFrame(mult_rows).to_csv(RESULTS_DIR / "multiplicity_consistency.csv", index=False)
    return {"multiplicity_rows": mult_rows}


# =============================================================================
# PART F: SINGLE SOURCE OF TRUTH (numbers_final.json + numbers_final.md)
# =============================================================================

def write_part_f_ssot(cfg: dict, e00: dict, part_a: dict, part_b: dict, part_c: dict, part_d: dict, part_e: dict) -> None:
    print("\n[Part F] Writing Single Source of Truth (numbers_final.json & numbers_final.md) ...")
    weights_dir = Path(cfg["paths"]["weights_dir"])
    repo_root = Path(cfg["paths"]["repo_root"])

    hashes = {
        "split_manifest_csv": sha256_file(Path(cfg["paths"]["split_manifestcached_predictions"])),
        "splits_json": sha256_file(Path(cfg["paths"]["splits_json"])),
        "e00_run_py": sha256_file(EXP_DIR / "01_cohort_freeze" / "run.py"),
        "e00b_run_py": sha256_file(E00B_DIR / "run.py"),
    }
    for wp in sorted(weights_dir.glob("*.cbm")) + sorted(E00B_WEIGHTS.glob("*.cbm")) + [
        repo_root / "research_paper/validation/stager_T1.cbm",
        repo_root / "research_paper/validation/stager_T1b.cbm",
    ]:
        if wp.exists():
            hashes[f"model/{wp.name}"] = sha256_file(wp)

    ssot = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": cfg["seed"],
        "n_bootstrap": cfg["n_bootstrap"],
        "n_permutations": cfg["n_permutations"],
        "sha256_registry": hashes,
        "cohort_summary": e00["cohort_summary"],
        "model_a_unified_test": e00["model_a_tiers"],
        "model_a_tier_specific_test": part_c["tier_specific_rows"],
        "model_b_regression_test": e00["model_b_regression"],
        "model_b_subgroups_history_test": e00["model_b_subgroups_history"],
        "model_b_coverage_test": e00["model_b_coverage"],
        "conversion_label_audit_test": part_a["summary"],
        "conversion_quintiles_test": part_a["quintiles"],
        "conversion_trend_tests": part_a["trends"],
        "conversion_paired_baselines": part_a["paired_baselines"],
        "conversion_12m_nonmono_diagnosis": part_a["nonmono_12m_detail"],
        "validation_only_selection": part_b["val_rows"],
        "paired_ablations_test": e00["paired_ablations"],
        "sequence_comparison_test": e00["sequence_comparison"],
        "sequence_paired_contrasts_test": part_e["sequence_paired_contrasts"],
        "multiplicity_and_consistency": part_d["multiplicity_rows"],
    }
    with open(RESULTS_DIR / "numbers_final.json", "w", encoding="utf-8") as f:
        json.dump(ssot, f, indent=2)

    # Human-readable Single Source of Truth markdown
    md = [
        "# Single Source of Truth: Citability Registry (`numbers_final.md`)",
        "",
        f"- **Seed / Resampling:** `seed={cfg['seed']}`, `B={cfg['n_bootstrap']}` patient-cluster bootstraps, `P={cfg['n_permutations']}` cluster permutations.",
        f"- **`split_manifest.csv` SHA-256:** `{hashes['split_manifest_csv']}`",
        f"- **`02_sequential_evaluation/run.py` SHA-256:** `{hashes['e00b_run_py']}`",
        "",
        "## Table 1: Cohort & Partition (`unified_visits.parquet` + `splits.json`)",
        "| Partition | Subjects | Raw Visits | Time-Axis Valid-DX Visits |",
        "|---|---:|---:|---:|",
    ]
    for k in ["train", "val", "test"]:
        sp = e00["cohort_summary"]["splits"][k]
        md.append(f"| {k.capitalize()} | {sp['subjects']:,} | {sp['raw_visits']:,} | {sp['time_axis_visits']:,} |")
    md.append(f"| **Total** | **{e00['cohort_summary']['time_axis_total_subjects']:,}** | **{e00['cohort_summary']['raw_total_visits']:,}** | **{e00['cohort_summary']['time_axis_total_visits']:,}** |")

    md += [
        "", "## Table 5: Model A Cross-Sectional Staging (`N=3,022` test visits, `456` subjects)",
        "| Tier | Unified `stager_model.cbm` Acc / F1 [95% CI] / ECE | Tier-Specific Acc / F1 [95% CI] / ECE / Val-T |",
        "|---|---|---|",
    ]
    for r in part_c["tier_specific_rows"]:
        md.append(
            f"| {r['tier']} | {r['unified_masked_acc']:.4f} / {r['unified_masked_macro_f1']:.4f} / {r['unified_masked_ece']:.4f} | "
            f"{r['tier_specific_acc']:.4f} / {r['tier_specific_macro_f1']:.4f} [{r['ci_lo']:.4f}, {r['ci_hi']:.4f}] / {r['tier_specific_ece']:.4f} / $T={r['val_temperature']:.4f}$ |"
        )

    md += [
        "", "## Table 6 & 7: Model B Multi-Horizon Forecasting (`progression_gbm_*` test anchors)",
        "| Target | Horizon | N Anchors (Subj.) | Test MAE [95% CI] | Persistence MAE | Slope MAE | $p_{\\text{perm}}$ vs Pers. |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in e00["model_b_regression"]:
        md.append(f"| {r['target']} | {r['horizon_m']}m | {r['n_anchors']:,} ({r['n_subjects']}) | {r['test_mae']:.4f} [{r['ci_lo']:.4f}, {r['ci_hi']:.4f}] | {r['persistence_mae']:.4f} | {r['slope_mae']:.4f} | {r['p_perm_vs_pers']:.4f} |")

    md += [
        "", "## Table 8: Conversion Label Audit (`exp10` CN+MCI Cohort vs AD-Only & MCI-Only)",
        "| Definition | Horizon | N Anchors (Events, Subj.) | AUROC [95% CI] | PR-AUC | BSS | ECE | JT z ($p_{\\text{inc}}$) |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    tr_map = {(x["definition"], x["horizon_m"]): x for x in part_a["trends"]}
    for r in part_a["summary"]:
        tr_i = tr_map[(r["definition"], r["horizon_m"])]
        md.append(
            f"| `{r['definition']}` | {r['horizon_m']}m | {r['n_anchors']:,} ({r['n_events']}, {r['n_subjects']}) | "
            f"{r['auroc']:.4f} [{r['ci_lo']:.4f}, {r['ci_hi']:.4f}] | {r['pr_auc']:.4f} | {r['bss']:+.4f} | {r['ece']:.4f} | {tr_i['jt_z']:.2f} ({tr_i['jt_p_inc']:.2e}) |"
        )

    md += [
        "", "## Part B: Validation-Only Model Selection (`df_val` / `anc_va` ONLY)",
        "| Task | Candidate | N Units (Subj.) | Val Metric | Value [95% CI] |",
        "|---|---|---:|---|---:|",
    ]
    for r in part_b["val_rows"]:
        md.append(f"| {r['task']} | {r['candidate']} | {r['n_units']:,} ({r['n_subjects']}) | {r['metric']} | {r['value']:.4f} [{r['ci_lo']:.4f}, {r['ci_hi']:.4f}] |")

    md += [
        "", "## Table 9 & Part E: Sequence Comparison (`N=2,130` test windows, `350` subjects)",
        "| Task | Model | Acc % [95% CI] | Macro-F1 % | CE Loss |",
        "|---|---|---:|---:|---:|",
    ]
    for r in e00["sequence_comparison"]:
        md.append(f"| {r['window_task']} | {r['model']} | {r['accuracy_pct']:.2f}% [{r['acc_ci_lo_pct']:.2f}, {r['acc_ci_hi_pct']:.2f}] | {r['macro_f1_pct']:.2f}% | {r['cross_entropy_loss']:.4f} |")

    md += [
        "", "## Table 10 & Part D: Multiplicity-Adjusted Paired Contrasts (Holm-Bonferroni)",
        "| Family | Contrast | N Units (Subj.) | Delta [95% CI] | $p_{\\text{perm}}$ | $p_{\\text{Holm}}$ | CI/p Disagree? |",
        "|---|---|---:|---|---:|---:|---|",
    ]
    for r in part_d["multiplicity_rows"]:
        dis = "YES" if (r["disagree_ci_vs_perm"] or r["disagree_ci_vs_holm"]) else "No"
        md.append(f"| {r['family']} | {r['contrast']} | {r['n_units']:,} ({r['n_subjects']}) | {r['delta']:+.4f} [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] | {r['p_perm']:.4f} | {r['holm_p']:.4f} | {dis} |")

    (RESULTS_DIR / "numbers_final.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main():
    t0 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    E00B_WEIGHTS.mkdir(parents=True, exist_ok=True)

    cfg = load_config()
    FEATURE_TIERS, FORBIDDEN, _, _ = import_twin_constants(cfg)
    splits, _ = load_and_verify_splits(cfg)

    df_raw = load_unified_visits(cfg, use_v2=False)
    df_time = get_time_axis_df(df_raw)
    df_train = df_time[df_time["subject_id"].isin(splits["train"])].copy()
    df_val = df_time[df_time["subject_id"].isin(splits["val"])].copy()
    df_test = df_time[df_time["subject_id"].isin(splits["test"])].copy()

    assert len(set(df_train["subject_id"]) & set(df_val["subject_id"])) == 0
    assert len(set(df_train["subject_id"]) & set(df_test["subject_id"])) == 0
    assert len(set(df_val["subject_id"]) & set(df_test["subject_id"])) == 0

    e00 = json.load(open(E00_RESULTS / "e00_frozen_results.json", "r", encoding="utf-8"))

    if "--resume-from-b" in sys.argv:
        # Load already-completed Part A outputs + reconstruct 12m non-monotonicity tie detail in <1s
        t2b_cols = [c if c != "MMSCORE" else "MMSE" for c in FEATURE_TIERS["T2b"]]
        anc_te12 = build_anchors_with_history(df_test, 12, t2b_cols, cfg["horizon_tolerance_months"])
        te_nd12 = anc_te12[anc_te12["anchor_dx"] < 3].dropna(subset=["anchor_dx", "anchor_MMSE", "converted"]).copy().reset_index(drop=True)
        clf12 = CatBoostClassifier()
        clf12.load_model(str(Path(cfg["paths"]["weights_dir"]) / "progression_gbm_conv_12m.cbm"))
        p12 = clf12.predict_proba(te_nd12[clf12.feature_names_].astype(float))[:, 1]
        vc12 = pd.Series(np.round(p12, 6)).value_counts()
        q_df = pd.read_csv(RESULTS_DIR / "conversion_label_quintiles.csv")
        part_a = {
            "summary": pd.read_csv(RESULTS_DIR / "conversion_label_audit.csv").to_dict(orient="records"),
            "quintiles": q_df.to_dict(orient="records"),
            "trends": pd.read_csv(RESULTS_DIR / "conversion_trend_tests.csv").to_dict(orient="records"),
            "paired_baselines": pd.read_csv(RESULTS_DIR / "conversion_paired_baselines.csv").to_dict(orient="records"),
            "nonmono_12m_detail": {
                "n_total": len(p12),
                "n_unique_probs": int(len(np.unique(np.round(p12, 8)))),
                "top_tied_probabilities": {str(k): int(v) for k, v in vc12.head(8).items()},
                "quintiles": q_df[(q_df["definition"] == "i_any_worsening_CN_MCI") & (q_df["horizon_m"] == 12)].to_dict(orient="records"),
            },
        }
        print("[Part A] Loaded completed Part A CSVs + 12m tie diagnostics cleanly.")
    else:
        part_a = run_part_a(cfg, df_train, df_val, df_test, FEATURE_TIERS, FORBIDDEN)
    part_b = run_part_b_val_only(cfg, df_val, FEATURE_TIERS, FORBIDDEN)
    part_c = run_part_c_tier_specific(cfg, df_time, splits, FEATURE_TIERS, FORBIDDEN)
    part_e = run_part_e_sequences(cfg, df_train, df_val, df_test, FORBIDDEN)
    part_d = run_part_d_multiplicity(cfg, part_a, part_e)

    write_part_f_ssot(cfg, e00, part_a, part_b, part_c, part_d, part_e)
    print(f"\n[COMPLETE] 02_sequential_evaluation finished in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
