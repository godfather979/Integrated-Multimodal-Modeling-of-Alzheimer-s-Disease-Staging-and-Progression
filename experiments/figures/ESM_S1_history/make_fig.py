"""
Supplementary Fig. S1: Consultation history vs MMSE forecasting MAE (Negative / non-monotonic finding).
Reads strictly from 06_paper_tables_and_audit/results/model_b_subgroups_history_final.csv.
"""
from __future__ import annotations
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _fig_style import (
    apply_journal_style, W_DOUBLE_IN, save_pub_fig, panel_label,
    load_e00f_ssot, assert_close_ssot, E00F_RESULTS, COL_CN, COL_MCI, COL_AD,
)

OUT_DIR = Path(__file__).resolve().parent


def main():
    apply_journal_style()
    ssot = load_e00f_ssot()
    df = pd.read_csv(E00F_RESULTS / "model_b_subgroups_history_final.csv")
    h_keys = ["History_1visit", "History_2_3visits", "History_4plus"]
    h_lbls = ["1 visit", "2--3 visits", ">=4 visits"]

    # SSOT verify
    ss_sub = {(r["horizon_m"], r["stratum"]): r for r in ssot["model_b_subgroups_history_test"]}
    for h in [6, 12, 24]:
        for hk in h_keys:
            row = df[(df["horizon_m"] == h) & (df["stratum"] == hk)].iloc[0]
            assert_close_ssot(f"S1_{h}m_{hk}", row["model_mae"], ss_sub[(h, hk)]["model_mae"], 1e-4)

    fig, axes = plt.subplots(1, 3, figsize=(W_DOUBLE_IN, 2.95), dpi=300, sharey=True)
    plt.subplots_adjust(left=0.075, right=0.985, top=0.86, bottom=0.20, wspace=0.14)

    x = np.arange(len(h_keys))
    w = 0.35
    for idx, (h, ltr) in enumerate([(6, "a"), (12, "b"), (24, "c")]):
        ax = axes[idx]
        sub = df[df["horizon_m"] == h].set_index("stratum").loc[h_keys]
        m_v = sub["model_mae"].values
        elo = m_v - sub["ci_lo"].values
        ehi = sub["ci_hi"].values - m_v
        p_v = sub["persistence_mae"].values
        ax.bar(x - w / 2, m_v, width=w, color=COL_CN, edgecolor="#222222", lw=0.6,
               yerr=[elo, ehi], error_kw={"ecolor": "#111111", "lw": 0.8, "capsize": 2.2}, label="Model B")
        ax.bar(x + w / 2, p_v, width=w, color=COL_MCI, edgecolor="#222222", lw=0.6, hatch="//", label="Persistence")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{l}\n(n={int(sub.loc[k,'n_anchors'])})" for l, k in zip(h_lbls, h_keys)], fontsize=6.9)
        if idx == 0:
            ax.set_ylabel("MMSE MAE (points)")
            ax.legend(frameon=False, loc="upper left", fontsize=7.0)
        ax.set_ylim(0, 2.25)
        ax.text(0.5, 0.96, f"{h}-month horizon", transform=ax.transAxes, ha="center", va="top", fontsize=7.8, fontweight="bold")
        panel_label(ax, ltr)

    cap = (
        r"\textbf{Fig. S1} Prior consultation count vs.\ held-out test MMSE forecasting MAE across "
        r"\textbf{a} 6-month, \textbf{b} 12-month, and \textbf{c} 24-month horizons (negative finding: Model~B uses "
        r"only current-anchor predictors and shows non-monotonic error across prior visit depth, e.g., $1.420 \to 1.655 \to 1.380$ at 12~months)"
    )
    save_pub_fig(fig, OUT_DIR, "FigS1", cap)


if __name__ == "__main__":
    main()
