"""
Fig. 12: Sequence vs tabular accuracy (%) with 95% CIs across current_visit and next_visit windows.
Highlights that diagnostic persistence beats every model on next_visit prediction.
"""
from __future__ import annotations
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _fig_style import (
    apply_journal_style, W_DOUBLE_IN, save_pub_fig, panel_label,
    load_e00f_ssot, COL_CN, COL_MCI, COL_AD, COL_TEAL, COL_MUTED, COL_PURPLE,
)

OUT_DIR = Path(__file__).resolve().parent


def main():
    apply_journal_style()
    ssot = load_e00f_ssot()
    seq = ssot["sequence_comparison_test"]

    order = [
        ("BiLSTM_ZeroFill", "BiLSTM Zero-Fill", COL_MUTED, ""),
        ("BiLSTM_SentinelMask_neg999", "BiLSTM Sentinel (-999)", COL_MCI, "//"),
        ("BiLSTM_BinaryMask", "BiLSTM Binary Mask", COL_TEAL, "\\\\"),
        ("GRU_BinaryMask", "GRU Binary Mask", COL_PURPLE, ".."),
        ("CatBoost_NativeNaN", "CatBoost Native NaN", COL_CN, ""),
        ("Persistence_prev_DX", "Persistence (prev DX)", COL_AD, "xx"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(W_DOUBLE_IN, 3.2), dpi=300, sharey=True)
    plt.subplots_adjust(left=0.18, right=0.985, top=0.87, bottom=0.17, wspace=0.14)

    for ax, (task, ltr, title_sub) in zip(axes, [("next_visit", "a", "Next-visit prediction (prior 3 visits)"),
                                                  ("current_visit", "b", "Current-visit window")]):
        sub = {r["model"]: r for r in seq if r["window_task"] == task}
        ys = np.arange(len(order))[::-1]
        for yi, (mk, lbl, col, ht) in zip(ys, order):
            r = sub[mk]
            acc = r["accuracy_pct"]
            lo = r["acc_ci_lo_pct"]
            hi = r["acc_ci_hi_pct"]
            ax.barh(yi, acc, height=0.60, color=col, edgecolor="#222222", lw=0.6, hatch=ht, alpha=0.88)
            ax.errorbar(acc, yi, xerr=[[acc - lo], [hi - acc]], fmt="none", ecolor="#111111", lw=1.0, capsize=2.5)
            ax.text(hi + 0.5, yi, f"{acc:.2f}%", va="center", ha="left", fontsize=7.0, fontweight="bold")
        ax.set_yticks(ys)
        ax.set_yticklabels([x[1] for x in order] if task == "next_visit" else [""] * len(order), fontsize=7.5)
        ax.set_xlabel("Test accuracy (%)")
        ax.set_xlim(68, 97)
        ax.text(0.0, 1.03, title_sub, transform=ax.transAxes, fontsize=8.0, fontweight="bold", ha="left")
        panel_label(ax, ltr, x=-0.10 if task == "current_visit" else -0.35, y=1.04)

    nv = {r["model"]: r for r in seq if r["window_task"] == "next_visit"}
    cv = {r["model"]: r for r in seq if r["window_task"] == "current_visit"}
    cap = (
        r"\textbf{Fig. 12} Benchmark of missingness encodings and recurrent networks vs.\ native-sparsity CatBoost "
        r"on identical 3-visit held-out ADNI sequence windows ($N = 2{,}130$ windows across $350$ participants, 95\% cluster CIs): "
        rf"\textbf{{a}} strictly prospective next-visit prediction where diagnostic persistence (${nv['Persistence_prev_DX']['accuracy_pct']:.2f}\%$) beats every trained model "
        rf"($+6.71$ percentage points vs.\ CatBoost ${nv['CatBoost_NativeNaN']['accuracy_pct']:.2f}\%$, $p_{{\mathrm{{Holm}}}} < 0.001$); "
        rf"\textbf{{b}} current-visit window evaluation where binary masking aids BiLSTM ($+1.55$ points, $p_{{\mathrm{{Holm}}}} = 0.007$) "
        rf"and CatBoost (${cv['CatBoost_NativeNaN']['accuracy_pct']:.2f}\%$) slightly leads BiLSTM (${cv['BiLSTM_BinaryMask']['accuracy_pct']:.2f}\%$)"
    )
    save_pub_fig(fig, OUT_DIR, "Fig12", cap)


if __name__ == "__main__":
    main()
