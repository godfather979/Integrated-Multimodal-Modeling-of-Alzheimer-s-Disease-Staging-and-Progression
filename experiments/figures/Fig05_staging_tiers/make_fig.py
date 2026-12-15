"""
Fig. 5: Cross-sectional staging by tier (T1-T4) for E00f main test vs E09 confirmation.
a) Macro-F1 with 95% CIs (tier-specific main + E09 confirmation + faint unified collapse series)
b) Per-class recall (CN, MCI, AD) across T1b, T2b, T4
c) Expected Calibration Error (ECE) with 0.05 calibration reference line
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
    load_e00f_ssot, assert_close_ssot, E00F_RESULTS, E09_RESULTS,
    COL_CN, COL_MCI, COL_AD, COL_MUTED,
)

OUT_DIR = Path(__file__).resolve().parent


def main():
    apply_journal_style()
    ssot = load_e00f_ssot()
    df_f = pd.read_csv(E00F_RESULTS / "model_a_tiers_final.csv")
    df_c = pd.read_csv(E09_RESULTS / "e09_staging.csv")
    tiers = ["T1", "T1b", "T2a", "T2b", "T3", "T4"]
    df_f = df_f.set_index("tier").loc[tiers].reset_index()
    df_c = df_c.set_index("tier").loc[tiers].reset_index()

    # Loud SSOT assertions
    ssot_st = {r["tier"]: r for r in ssot["model_a_tier_specific_test"]}
    for _, r in df_f.iterrows():
        assert_close_ssot(f"Fig5_F1_{r['tier']}", r["tier_specific_macro_f1"], ssot_st[r["tier"]]["tier_specific_macro_f1"], 1e-4)
        assert_close_ssot(f"Fig5_ECE_{r['tier']}", r["tier_specific_ece"], ssot_st[r["tier"]]["tier_specific_ece"], 1e-4)

    fig, axes = plt.subplots(1, 3, figsize=(W_DOUBLE_IN, 3.1), dpi=300)
    plt.subplots_adjust(left=0.075, right=0.985, top=0.86, bottom=0.19, wspace=0.33)

    x = np.arange(len(tiers))

    # Panel a: Macro-F1
    ax = axes[0]
    ax.errorbar(
        x - 0.08, df_f["tier_specific_macro_f1"],
        yerr=[df_f["tier_specific_macro_f1"] - df_f["ci_lo"], df_f["ci_hi"] - df_f["tier_specific_macro_f1"]],
        fmt="o-", color=COL_CN, capsize=2.5, lw=1.2, ms=4.5, label="E00f Test (tier-specific)",
    )
    ax.errorbar(
        x + 0.08, df_c["macro_f1"],
        yerr=[df_c["macro_f1"] - df_c["ci_lo"], df_c["ci_hi"] - df_c["macro_f1"]],
        fmt="s--", color=COL_AD, capsize=2.5, lw=1.2, ms=4.3, label="E09 Confirmation (ADNI2/3)",
    )
    ax.plot(x, df_f["unified_masked_macro_f1"], "^:", color=COL_MUTED, alpha=0.75, lw=0.9, ms=3.8, label="E00f Unified (masked)")
    ax.set_xticks(x)
    ax.set_xticklabels(tiers)
    ax.set_xlabel("Availability tier")
    ax.set_ylabel("Macro-F1")
    ax.set_ylim(0.22, 0.88)
    ax.legend(frameon=False, loc="lower right", fontsize=6.7)
    panel_label(ax, "a")

    # Panel b: Per-class recall for T1b, T2b, T4
    ax = axes[1]
    sel = ["T1b", "T2b", "T4"]
    sub_f = df_f.set_index("tier").loc[sel]
    sub_c = df_c.set_index("tier").loc[sel]
    xs = np.arange(len(sel))
    bw = 0.12
    cls_specs = [("CN", "rec_CN", COL_CN), ("MCI", "rec_MCI", COL_MCI), ("AD", "rec_AD", COL_AD)]
    for k, (cl, colname, color) in enumerate(cls_specs):
        off_f = (k - 1) * 2 * bw - bw / 2
        off_c = off_f + bw
        ax.bar(xs + off_f, sub_f[colname], width=bw, color=color, edgecolor="#222222", lw=0.5, label=f"{cl} (E00f)")
        ax.bar(xs + off_c, sub_c[colname], width=bw, color=color, edgecolor="#222222", lw=0.5, alpha=0.55, hatch="//", label=f"{cl} (E09)")
    ax.set_xticks(xs)
    ax.set_xticklabels(sel)
    ax.set_xlabel("Representative tier")
    ax.set_ylabel("Class recall")
    ax.set_ylim(0.0, 1.02)
    ax.legend(frameon=False, ncol=2, loc="upper left", fontsize=6.0, columnspacing=0.6)
    panel_label(ax, "b")

    # Panel c: ECE
    ax = axes[2]
    ax.plot(x, df_f["tier_specific_ece"], "o-", color=COL_CN, lw=1.2, ms=4.5, label="E00f Test")
    ax.plot(x, df_c["ece"], "s--", color=COL_AD, lw=1.2, ms=4.3, label="E09 Confirmation")
    ax.axhline(0.05, color="#444444", ls="--", lw=0.8, label="Threshold (0.05)")
    ax.set_xticks(x)
    ax.set_xticklabels(tiers)
    ax.set_xlabel("Availability tier")
    ax.set_ylabel("Expected Calibration Error (ECE)")
    ax.set_ylim(0.0, 0.19)
    ax.legend(frameon=False, loc="upper right", fontsize=6.8)
    panel_label(ax, "c")

    cap = (
        r"\textbf{Fig. 5} Cross-sectional syndromic staging across modality tiers (T1--T4) comparing tier-specific CatBoost "
        r"models on the main held-out test split ($N = 3{,}022$ consultations, $456$ participants) and the enrollment-cohort "
        r"ADNI2/ADNI3 confirmation set ($N = 10{,}178$ consultations, $1{,}440$ participants): "
        r"\textbf{a} Macro-F1 with 95\% patient-cluster bootstrap CIs and unified-model masking collapse at T1/T1b; "
        r"\textbf{b} per-class recall for CN, MCI, and AD across T1b, T2b, and T4; "
        r"\textbf{c} Expected Calibration Error with the pre-specified $0.05$ confirmation calibration bound"
    )
    save_pub_fig(fig, OUT_DIR, "Fig5", cap)


if __name__ == "__main__":
    main()
