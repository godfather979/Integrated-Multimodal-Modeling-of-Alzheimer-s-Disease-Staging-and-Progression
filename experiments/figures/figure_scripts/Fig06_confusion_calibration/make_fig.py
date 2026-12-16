"""
Fig. 6: Row-normalized confusion matrices for T1b, T2b, T4 (top row a-c)
and reliability diagrams with confidence histograms for T2b and T4 (bottom row d-e).
Evaluated strictly on E00f held-out test consultations (N = 3,022) and verified vs numbers_final.json.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _fig_style import (
    apply_journal_style, W_DOUBLE_IN, save_pub_fig, panel_label,
    load_e00f_ssot, assert_close_ssot, E00F_PARQUET, PRIVATE_DIR, COL_CN, COL_AD,
)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from _common.loaders import get_time_axis_df, load_and_verify_splits, load_config
from _common.metrics import compute_multiclass_ece, softmax

OUT_DIR = Path(__file__).resolve().parent


def reliability_bins(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10):
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == y_true).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    xs, accs, cnts = [], [], []
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        m = (conf >= lo) & (conf <= hi) if b == 0 else (conf > lo) & (conf <= hi)
        if m.sum() > 0:
            xs.append(float(conf[m].mean()))
            accs.append(float(acc[m].mean()))
            cnts.append(int(m.sum()))
        else:
            xs.append((lo + hi) / 2)
            accs.append(np.nan)
            cnts.append(0)
    return np.array(xs), np.array(accs), np.array(cnts), conf


def main():
    apply_journal_style()
    ssot = load_e00f_ssot()
    ssot_st = {r["tier"]: r for r in ssot["model_a_tier_specific_test"]}

    cfg = load_config()
    splits, _ = load_and_verify_splits(cfg)
    df_raw = pd.read_parquet(E00F_PARQUET)
    if "MMSCORE" in df_raw.columns:
        df_raw["MMSE"] = df_raw["MMSCORE"].fillna(df_raw["MMSE"])
        df_raw = df_raw.drop(columns=["MMSCORE"])
    df_te = get_time_axis_df(df_raw)
    df_te = df_te[df_te["subject_id"].isin(splits["test"])].copy().reset_index(drop=True)
    y_te = df_te["DX_label"].values
    assert len(df_te) == 3022

    probs_dict = {}
    cms = {}
    for tier in ["T1b", "T2b", "T4"]:
        clf = CatBoostClassifier()
        clf.load_model(str(PRIVATE_DIR / f"e00f_weights/stager_tier_specific_{tier}_e00f.cbm"))
        T_val = float(ssot_st[tier]["val_temperature"])
        X = df_te[list(clf.feature_names_)].astype(float)
        p = softmax(clf.predict(X, prediction_type="RawFormulaVal"), T_val)
        ece = compute_multiclass_ece(p, y_te, n_bins=10)
        assert_close_ssot(f"Fig6_ECE_{tier}", ece, ssot_st[tier]["tier_specific_ece"], 5e-4)
        probs_dict[tier] = p
        pr = p.argmax(axis=1)
        cm = np.zeros((3, 3), dtype=int)
        for i in range(3):
            for j in range(3):
                cm[i, j] = int(((y_te == i) & (pr == j)).sum())
        cms[tier] = cm
        assert cm[0, 0] == ssot_st[tier]["cm_CN_CN"] and cm[2, 2] == ssot_st[tier]["cm_AD_AD"]

    fig = plt.figure(figsize=(W_DOUBLE_IN, 5.1), dpi=300)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.05], hspace=0.45, wspace=0.35, left=0.075, right=0.985, top=0.93, bottom=0.09)

    labels = ["CN", "MCI", "AD"]
    for idx, (tier, ltr) in enumerate([("T1b", "a"), ("T2b", "b"), ("T4", "c")]):
        ax = fig.add_subplot(gs[0, idx])
        cm = cms[tier]
        row_pct = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(row_pct, cmap="Blues", vmin=0.0, vmax=1.0)
        for i in range(3):
            for j in range(3):
                v = row_pct[i, j]
                col_txt = "white" if v > 0.55 else "#111111"
                ax.text(j, i, f"{v*100:.1f}%\n({cm[i,j]})", ha="center", va="center", fontsize=6.9, color=col_txt)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(labels)
        ax.set_yticks([0, 1, 2])
        ax.set_yticklabels(labels if idx == 0 else ["", "", ""])
        ax.set_xlabel(f"Predicted ({tier})")
        if idx == 0:
            ax.set_ylabel("True diagnosis")
        ax.spines["top"].set_visible(True)
        ax.spines["right"].set_visible(True)
        panel_label(ax, ltr, x=-0.18, y=1.06)

    # Bottom row: Reliability diagrams + confidence histogram for T2b (col 0:1) & T4 (col 1:3 -> split 2 clean wide panels)
    gs_bot = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], hspace=0.45, wspace=0.32, left=0.085, right=0.98, top=0.93, bottom=0.09)
    for bidx, (tier, ltr, col) in enumerate([("T2b", "d", COL_CN), ("T4", "e", COL_AD)]):
        ax = fig.add_subplot(gs_bot[1, bidx])
        xs, accs, cnts, conf = reliability_bins(probs_dict[tier], y_te, n_bins=10)
        ece_v = ssot_st[tier]["tier_specific_ece"]
        T_v = ssot_st[tier]["val_temperature"]
        ax.plot([0.3, 1.0], [0.3, 1.0], "--", color="#555555", lw=0.8, label="Perfect calibration")
        m_ok = ~np.isnan(accs)
        ax.plot(xs[m_ok], accs[m_ok], "o-", color=col, lw=1.2, ms=4.5, label=f"{tier} (T={T_v:.3f}, ECE={ece_v:.4f})")
        # Overlay subtle normalized confidence histogram at bottom
        ax2 = ax.twinx()
        ax2.hist(conf, bins=np.linspace(0.3, 1.0, 15), color=col, alpha=0.18, edgecolor=col, lw=0.4)
        ax2.set_ylabel("Test visits", fontsize=7.5, color="#555555")
        ax2.tick_params(axis="y", labelsize=7.0, colors="#555555")
        ax2.set_ylim(0, len(conf) * 0.65)
        ax2.spines["top"].set_visible(False)

        ax.set_xlim(0.32, 1.02)
        ax.set_ylim(0.32, 1.02)
        ax.set_xlabel("Mean predicted confidence")
        ax.set_ylabel("Empirical accuracy")
        ax.legend(frameon=False, loc="upper left", fontsize=7.3)
        panel_label(ax, ltr, x=-0.16, y=1.06)

    cap = (
        r"\textbf{Fig. 6} Confusion structures and temperature-scaled reliability across representative clinical tiers "
        r"on held-out ADNI test consultations ($N = 3{,}022$, $456$ participants): "
        r"\textbf{a}--\textbf{c} row-normalized confusion matrices (with consultation counts) for tier-specific "
        r"T1b, T2b, and T4 models; \textbf{d}, \textbf{e} 10-bin reliability diagrams and confidence histograms "
        r"(right axis) for T2b ($T = 0.8632$, $\mathrm{ECE} = 0.0151$) and T4 ($T = 0.9094$, $\mathrm{ECE} = 0.0214$)"
    )
    save_pub_fig(fig, OUT_DIR, "Fig6", cap)


if __name__ == "__main__":
    main()
