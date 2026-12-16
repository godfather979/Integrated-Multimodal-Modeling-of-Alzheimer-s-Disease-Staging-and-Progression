"""
Fig. 8: Multi-horizon forecasting MAE with 95% CIs for Model B vs Persistence vs Linear Slope.
Three panels (a: MMSE, b: CDGLOBAL, c: ADAS-Cog 11 / TOTSCORE) across 6/12/24m;
asterisks (*) indicate Holm-significant Model B gains vs Persistence within forecasting (m=13).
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
    load_e00f_ssot, assert_close_ssot, E00F_RESULTS, COL_CN, COL_MCI, COL_MUTED,
)

OUT_DIR = Path(__file__).resolve().parent


def main():
    apply_journal_style()
    ssot = load_e00f_ssot()
    reg_df = pd.read_csv(E00F_RESULTS / "model_b_regression_final.csv")
    holm_df = pd.read_csv(E00F_RESULTS / "paired_contrasts_holm_final.csv")
    h_map = holm_df.set_index("contrast")["holm_p"].to_dict()

    for r in ssot["model_b_regression_test"]:
        sub = reg_df[(reg_df["target"] == r["target"]) & (reg_df["horizon_m"] == r["horizon_m"])].iloc[0]
        assert_close_ssot(f"Fig8_{r['target']}_{r['horizon_m']}m", sub["test_mae"], r["test_mae"], 1e-4)

    fig, axes = plt.subplots(1, 3, figsize=(W_DOUBLE_IN, 3.1), dpi=300)
    plt.subplots_adjust(left=0.07, right=0.985, top=0.86, bottom=0.19, wspace=0.33)

    specs = [
        ("MMSE", "MMSE MAE (points)", "a"),
        ("CDGLOBAL", "CDR-Global MAE (score)", "b"),
        ("TOTSCORE", "ADAS-Cog 11 MAE (points)", "c"),
    ]
    horizons = [6, 12, 24]
    x = np.arange(len(horizons))
    w = 0.26

    for idx, (tgt, ylabel, ltr) in enumerate(specs):
        ax = axes[idx]
        sub = reg_df[reg_df["target"] == tgt].set_index("horizon_m").loc[horizons]
        mae_m = sub["test_mae"].values
        err_lo = mae_m - sub["ci_lo"].values
        err_hi = sub["ci_hi"].values - mae_m
        mae_p = sub["persistence_mae"].values
        mae_s = sub["slope_mae"].values

        ax.bar(x - w, mae_m, width=w, color=COL_CN, edgecolor="#222222", lw=0.6,
               yerr=[err_lo, err_hi], error_kw={"ecolor": "#111111", "lw": 0.8, "capsize": 2.3}, label="Model B (CatBoost)")
        ax.bar(x, mae_p, width=w, color=COL_MCI, edgecolor="#222222", lw=0.6, hatch="//", label="Persistence")
        ax.bar(x + w, mae_s, width=w, color=COL_MUTED, edgecolor="#222222", lw=0.6, alpha=0.65, hatch="..", label="Linear slope")

        # Mark Holm-significant contrasts vs persistence
        for xi, h, ytop in zip(x, horizons, sub["ci_hi"].values):
            hp = float(h_map[f"{tgt}@{h}m vs Persistence"])
            if hp < 0.05:
                tag = "**" if hp < 0.01 else "*"
                ax.text(xi - w, ytop + 0.03 * np.max(mae_s), tag, ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=COL_CN)

        ax.set_xticks(x)
        ax.set_xticklabels([f"{h} mo\n(n={int(sub.loc[h, 'n_anchors'])})" for h in horizons], fontsize=7.4)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, np.max(mae_s) * 1.18)
        if idx == 0:
            ax.legend(frameon=False, loc="upper left", fontsize=6.9)
        panel_label(ax, ltr)

    cap = (
        r"\textbf{Fig. 8} Multi-horizon cognitive and functional trajectory forecasting Mean Absolute Error (MAE) "
        r"on held-out ADNI test anchors comparing Model~B (95\% patient-cluster CIs), naive persistence, and linear slope "
        r"extrapolation across 6-, 12-, and 24-month horizons for \textbf{a} MMSE, \textbf{b} CDR-Global, and \textbf{c} ADAS-Cog~11 "
        r"($*p_{\mathrm{Holm}} < 0.05$, $**p_{\mathrm{Holm}} < 0.01$ vs.\ persistence within the $m=13$ forecasting family; "
        r"CDR-Global does not beat persistence after Holm adjustment)"
    )
    save_pub_fig(fig, OUT_DIR, "Fig8", cap)


if __name__ == "__main__":
    main()
