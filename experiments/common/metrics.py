"""
Shared evaluation metrics, patient-cluster bootstrap CIs, and paired permutation tests.
"""

from __future__ import annotations
from typing import Callable, Dict, List, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_recall_curve,
    auc,
    roc_auc_score,
)


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / float(temperature)
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def compute_multiclass_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """10-bin uniform top-confidence ECE matching exp09_baseline_stager.py."""
    confidences = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    correct = (preds == labels).astype(float)
    ece = 0.0
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        if hi == 1.0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        if mask.sum() == 0:
            continue
        acc = correct[mask].mean()
        conf = confidences[mask].mean()
        ece += (mask.sum() / len(labels)) * abs(acc - conf)
    return float(ece)


def compute_mean_entropy(probs: np.ndarray) -> float:
    clipped = np.clip(probs, 1e-12, 1.0)
    return float(np.mean(-np.sum(clipped * np.log(clipped), axis=1)))


def compute_binary_calibration(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 5) -> dict:
    """Binary ECE, Brier score, reference Brier, and BSS matching exp10_progression.py."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    table = []
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        if hi == 1.0:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        n = int(mask.sum())
        if n == 0:
            continue
        obs_rate = float(np.mean(y_true[mask]))
        pred_rate = float(np.mean(y_prob[mask]))
        ece += (n / len(y_true)) * abs(obs_rate - pred_rate)
        table.append({"bin": f"[{lo:.1f}, {hi:.1f})", "count": n, "pred_mean": round(pred_rate, 4), "obs_rate": round(obs_rate, 4)})
    brier = float(np.mean((y_prob - y_true) ** 2))
    base_rate = float(np.mean(y_true))
    brier_ref = float(base_rate * (1.0 - base_rate))
    bss = float(1.0 - (brier / brier_ref)) if brier_ref > 1e-9 else 0.0
    return {
        "ece": float(ece),
        "brier": brier,
        "brier_ref": brier_ref,
        "bss": bss,
        "base_rate": base_rate,
        "table": table,
    }


def compute_pr_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    return float(auc(rec, prec))


def fast_macro_f1_from_cm(cm: np.ndarray) -> float:
    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0).astype(float) - tp
    fn = cm.sum(axis=1).astype(float) - tp
    denom = 2.0 * tp + fp + fn
    f1 = np.where(denom > 0, 2.0 * tp / np.where(denom > 0, denom, 1.0), 0.0)
    return float(np.mean(f1))


def cluster_bootstrap_macro_f1_fast(
    subject_ids: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Exact patient-cluster bootstrap for 3-class Macro-F1 using per-subject confusion matrices."""
    unique_sids = np.unique(subject_ids)
    n_subs = len(unique_sids)
    sid_cms = np.zeros((n_subs, 3, 3), dtype=np.int64)
    for k, s in enumerate(unique_sids):
        idx = np.where(subject_ids == s)[0]
        for yt, yp in zip(y_true[idx], y_pred[idx]):
            sid_cms[k, int(yt), int(yp)] += 1
    obs_cm = sid_cms.sum(axis=0)
    point = fast_macro_f1_from_cm(obs_cm)
    rng = np.random.default_rng(seed)
    boot_vals = []
    for _ in range(n_boot):
        draw = rng.integers(0, n_subs, size=n_subs)
        cm = sid_cms[draw].sum(axis=0)
        if np.any(cm.sum(axis=1) == 0):
            continue
        boot_vals.append(fast_macro_f1_from_cm(cm))
    lo, hi = np.percentile(boot_vals, [2.5, 97.5]) if boot_vals else (point, point)
    return point, float(lo), float(hi)


def cluster_bootstrap_mae_fast(
    subject_ids: np.ndarray,
    abs_errors: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Exact patient-cluster bootstrap for MAE using per-subject sum & count (20x faster)."""
    point = float(np.mean(abs_errors))
    unique_sids = np.unique(subject_ids)
    n_subs = len(unique_sids)
    sums = np.zeros(n_subs, dtype=float)
    cnts = np.zeros(n_subs, dtype=float)
    for k, s in enumerate(unique_sids):
        idx = np.where(subject_ids == s)[0]
        sums[k] = abs_errors[idx].sum()
        cnts[k] = len(idx)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_subs, size=(n_boot, n_subs))
    boot_vals = sums[draws].sum(axis=1) / cnts[draws].sum(axis=1)
    lo, hi = np.percentile(boot_vals, [2.5, 97.5])
    return point, float(lo), float(hi)


def cluster_bootstrap_ci(
    subject_ids: np.ndarray,
    metric_fn: Callable[[np.ndarray], float],
    n_boot: int = 1000,
    seed: int = 42,
    min_classes_arr: np.ndarray | None = None,
) -> Tuple[float, float, float]:
    """
    Patient-cluster bootstrap (resampling unique subjects with replacement).
    Returns (point_estimate, lo_95, hi_95).
    """
    all_idx = np.arange(len(subject_ids))
    point = float(metric_fn(all_idx))
    rng = np.random.default_rng(seed)
    unique_sids = np.unique(subject_ids)
    n_subs = len(unique_sids)
    sid_to_idx = {sid: np.where(subject_ids == sid)[0] for sid in unique_sids}
    req_classes = len(np.unique(min_classes_arr)) if min_classes_arr is not None else None

    boot_vals = []
    for _ in range(n_boot):
        sample_sids = rng.choice(unique_sids, size=n_subs, replace=True)
        boot_idx = np.concatenate([sid_to_idx[s] for s in sample_sids])
        if req_classes is not None and len(np.unique(min_classes_arr[boot_idx])) < req_classes:
            continue
        try:
            boot_vals.append(float(metric_fn(boot_idx)))
        except Exception:
            pass
    if not boot_vals:
        return point, point, point
    lo, hi = np.percentile(boot_vals, [2.5, 97.5])
    return point, float(lo), float(hi)


def paired_cluster_bootstrap_and_perm(
    subject_ids: np.ndarray,
    metric_diff_fn: Callable[[np.ndarray], float],
    row_loss_a: np.ndarray | None = None,
    row_loss_b: np.ndarray | None = None,
    n_boot: int = 1000,
    n_perm: int = 10000,
    seed: int = 42,
    min_classes_arr: np.ndarray | None = None,
) -> dict:
    """
    Paired patient-cluster bootstrap 95% CI AND cluster-level sign-flip permutation p-value.
    If row_loss_a / row_loss_b (per-visit losses or scores) are supplied, cluster-level
    subject-mean paired permutation flips the subject's cluster vector sign randomly.
    Otherwise falls back to bootstrap two-sided p-value (exact note recorded).
    """
    all_idx = np.arange(len(subject_ids))
    obs_delta = float(metric_diff_fn(all_idx))
    rng = np.random.default_rng(seed)
    unique_sids = np.unique(subject_ids)
    n_subs = len(unique_sids)
    sid_to_idx = {sid: np.where(subject_ids == sid)[0] for sid in unique_sids}
    req_classes = len(np.unique(min_classes_arr)) if min_classes_arr is not None else None

    boot_vals = []
    for _ in range(n_boot):
        sample_sids = rng.choice(unique_sids, size=n_subs, replace=True)
        boot_idx = np.concatenate([sid_to_idx[s] for s in sample_sids])
        if req_classes is not None and len(np.unique(min_classes_arr[boot_idx])) < req_classes:
            continue
        try:
            boot_vals.append(float(metric_diff_fn(boot_idx)))
        except Exception:
            pass
    lo, hi = np.percentile(boot_vals, [2.5, 97.5]) if boot_vals else (obs_delta, obs_delta)
    boot_arr = np.asarray(boot_vals, dtype=float)
    p_boot = float(2.0 * min(np.mean(boot_arr <= 0.0), np.mean(boot_arr >= 0.0))) if len(boot_arr) else 1.0
    p_boot = min(1.0, max(1.0 / max(1, len(boot_arr)), p_boot))

    p_perm = None
    if row_loss_a is not None and row_loss_b is not None:
        # Cluster-sum differences per subject: preserves correlation within participant
        cluster_diffs = np.array([
            np.sum(row_loss_b[sid_to_idx[s]] - row_loss_a[sid_to_idx[s]])
            for s in unique_sids
        ], dtype=float)
        obs_mean_diff = float(np.sum(cluster_diffs) / len(subject_ids))
        signs = rng.choice([-1.0, 1.0], size=(n_perm, n_subs))
        perm_stats = (signs @ cluster_diffs) / len(subject_ids)
        p_perm = float((np.sum(np.abs(perm_stats) >= abs(obs_mean_diff)) + 1.0) / (n_perm + 1.0))

    return {
        "delta": obs_delta,
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "p_boot": p_boot,
        "p_perm": p_perm if p_perm is not None else p_boot,
        "perm_method": "cluster_sign_flip" if p_perm is not None else "bootstrap_two_sided",
    }
