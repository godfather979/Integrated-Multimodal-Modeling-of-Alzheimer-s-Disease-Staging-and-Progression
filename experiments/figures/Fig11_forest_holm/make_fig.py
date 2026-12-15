"""
Fig. 11: Clean 4-panel forest plot of all 47 paired statistical contrasts
across the four Holm-Bonferroni families (staging, forecasting, conversion, sequence).

Zero overlaps: short mapped y-labels on dedicated left axis margins, monospace p / p_Holm
column at x=1.03 outside the axes, grouped 6m/12m/24m conversion rows, and programmatic
bounding-box collision assertion before saving.
"""
from __future__ import annotations
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _fig_style import (
    load_e00f_ssot, assert_close_ssot, E00F_RESULTS, ROOT_DIR,
)

OUT_DIR = Path(__file__).resolve().parent
PAPER_FIG_DIR = ROOT_DIR / "paper" / "figures"

SIG_BLUE = "#1f77b4"
NS_GRAY = "#7f7f7f"
BAND_GRAY = "#F3F4F6"

# Full mapping from raw registry contrast strings to concise labels (<= 38 chars)
CONTRAST_LABELS = {
    # Family 1: Staging (m=6)
    "Staging: CSF (T3 vs T2b) [ABETA non-null]": "CSF: T3 vs T2b (CSF)",
    "Staging: Isolated MRI (T2b+MRI vs T2b) [mri_obs==1]": "MRI only: T2b+MRI vs T2b",
    "Staging: Multimodal (T4 vs T2b) [mri_obs==1]": "Multimodal: T4 vs T2b (MRI)",
    "Staging: Complete CSF+MRI (T4 vs T2b) [ABETA & mri_obs==1]": "CSF+MRI: T4 vs T2b (both)",
    "Staging: APOE in T1 (T1 vs T1_noAPOE)": "APOE in T1: with vs w/o APOE",
    "Staging: APOE in T2b (T2b vs T2b_noAPOE)": "APOE in T2b: with vs w/o APOE",
    # Family 2: Forecasting (m=13)
    "Forecast 12m MMSE: +MRI vs Base (all valid test anchors)": "+MRI vs Base, all anchors",
    "Forecast 12m MMSE: +MRI vs Base (mri_obs==1 anchors only)": "+MRI vs Base, MRI-observed",
    "Forecast 12m MMSE: +Vitals vs Base (all valid test anchors)": "+Vitals vs Base, all anchors",
    "Forecast 12m MMSE: +Vitals vs Base (vitals_obs==1 anchors only)": "+Vitals vs Base, vitals-observed",
    "MMSE@6m vs Persistence": "MMSE 6m vs Persistence",
    "CDGLOBAL@6m vs Persistence": "CDR-Global 6m vs Persistence",
    "TOTSCORE@6m vs Persistence": "ADAS-Cog 11 6m vs Persistence",
    "MMSE@12m vs Persistence": "MMSE 12m vs Persistence",
    "CDGLOBAL@12m vs Persistence": "CDR-Global 12m vs Persistence",
    "TOTSCORE@12m vs Persistence": "ADAS-Cog 11 12m vs Persistence",
    "MMSE@24m vs Persistence": "MMSE 24m vs Persistence",
    "CDGLOBAL@24m vs Persistence": "CDR-Global 24m vs Persistence",
    "TOTSCORE@24m vs Persistence": "ADAS-Cog 11 24m vs Persistence",
    # Family 3: Conversion (m=18), grouped by 6m / 12m / 24m
    "Primary: AD-only (MCI) @6m vs Stage+MMSE_LogReg": "MCI->AD vs Stage+MMSE",
    "Primary: AD-only (MCI) @6m vs Stage_only_LogReg": "MCI->AD vs Stage-only",
    "Secondary: AD-only (CN+MCI) @6m vs Stage+MMSE_LogReg": "CN+MCI->AD vs Stage+MMSE",
    "Secondary: AD-only (CN+MCI) @6m vs Stage_only_LogReg": "CN+MCI->AD vs Stage-only",
    "Supplementary: Any worsening (CN+MCI) @6m vs Stage+MMSE_LogReg": "Worsening vs Stage+MMSE",
    "Supplementary: Any worsening (CN+MCI) @6m vs Stage_only_LogReg": "Worsening vs Stage-only",
    "Primary: AD-only (MCI) @12m vs Stage+MMSE_LogReg": "MCI->AD vs Stage+MMSE",
    "Primary: AD-only (MCI) @12m vs Stage_only_LogReg": "MCI->AD vs Stage-only",
    "Secondary: AD-only (CN+MCI) @12m vs Stage+MMSE_LogReg": "CN+MCI->AD vs Stage+MMSE",
    "Secondary: AD-only (CN+MCI) @12m vs Stage_only_LogReg": "CN+MCI->AD vs Stage-only",
    "Supplementary: Any worsening (CN+MCI) @12m vs Stage+MMSE_LogReg": "Worsening vs Stage+MMSE",
    "Supplementary: Any worsening (CN+MCI) @12m vs Stage_only_LogReg": "Worsening vs Stage-only",
    "Primary: AD-only (MCI) @24m vs Stage+MMSE_LogReg": "MCI->AD vs Stage+MMSE",
    "Primary: AD-only (MCI) @24m vs Stage_only_LogReg": "MCI->AD vs Stage-only",
    "Secondary: AD-only (CN+MCI) @24m vs Stage+MMSE_LogReg": "CN+MCI->AD vs Stage+MMSE",
    "Secondary: AD-only (CN+MCI) @24m vs Stage_only_LogReg": "CN+MCI->AD vs Stage-only",
    "Supplementary: Any worsening (CN+MCI) @24m vs Stage+MMSE_LogReg": "Worsening vs Stage+MMSE",
    "Supplementary: Any worsening (CN+MCI) @24m vs Stage_only_LogReg": "Worsening vs Stage-only",
    # Family 4: Sequence windows (m=10)
    "[next_visit] BinaryMask BiLSTM vs ZeroFill BiLSTM": "Next: Mask vs ZeroFill (BiLSTM)",
    "[next_visit] BinaryMask BiLSTM vs Sentinel BiLSTM": "Next: Mask vs Sentinel (BiLSTM)",
    "[next_visit] CatBoost vs ZeroFill BiLSTM": "Next: CatBoost vs ZeroFill",
    "[next_visit] CatBoost vs Sentinel BiLSTM": "Next: CatBoost vs Sentinel",
    "[next_visit] Persistence vs CatBoost": "Next: Persistence vs CatBoost",
    "[current_visit] BinaryMask BiLSTM vs ZeroFill BiLSTM": "Curr: Mask vs ZeroFill (BiLSTM)",
    "[current_visit] BinaryMask BiLSTM vs Sentinel BiLSTM": "Curr: Mask vs Sentinel (BiLSTM)",
    "[current_visit] CatBoost vs ZeroFill BiLSTM": "Curr: CatBoost vs ZeroFill",
    "[current_visit] CatBoost vs Sentinel BiLSTM": "Curr: CatBoost vs Sentinel",
    "[current_visit] Persistence vs CatBoost": "Curr: Persistence vs CatBoost",
}


def setup_fonts():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7.0,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 7.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def fmt_p(p: float) -> str:
    return "<0.001" if float(p) < 0.001 else f"{float(p):.3f}"


def check_all_text_overlaps(fig, extra_texts=(), ci_boxes=()):
    """Assert zero text-text collisions, zero text vs whisker/marker collisions, and zero figure-edge clipping."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_bb = fig.get_window_extent(renderer=renderer)

    seen_ids = set()
    collected = []

    def add_txt(t):
        if id(t) in seen_ids:
            return
        seen_ids.add(id(t))
        s = t.get_text().strip()
        if s:
            collected.append((s.replace("\n", " "), t, t.get_window_extent(renderer=renderer)))

    for t in list(fig.texts) + list(extra_texts):
        add_txt(t)
    for ax in fig.axes:
        for t in list(ax.texts) + list(ax.get_xticklabels()) + list(ax.get_yticklabels()) + [ax.xaxis.label, ax.yaxis.label]:
            add_txt(t)

    overlaps = []
    clips = []
    for txt, _, bb in collected:
        if bb.x0 < fig_bb.x0 + 0.5 or bb.x1 > fig_bb.x1 - 0.5 or bb.y0 < fig_bb.y0 + 0.5 or bb.y1 > fig_bb.y1 - 0.5:
            clips.append(f"CLIP('{txt}': {tuple(round(v, 1) for v in bb.bounds)} vs fig {tuple(round(v, 1) for v in fig_bb.bounds)})")

    for i in range(len(collected)):
        t1, _, b1 = collected[i]
        b1s = b1.shrunk(0.98, 0.96)
        for j in range(i + 1, len(collected)):
            t2, _, b2 = collected[j]
            b2s = b2.shrunk(0.98, 0.96)
            if b1s.overlaps(b2s):
                overlaps.append(f"OVERLAP('{t1}' vs '{t2}')")

    for ax, ci_lo, ci_hi, yi, label in ci_boxes:
        p0 = ax.transData.transform((ci_lo, yi - 0.25))
        p1 = ax.transData.transform((ci_hi, yi + 0.25))
        from matplotlib.transforms import Bbox
        wbb = Bbox([[min(p0[0], p1[0]) - 3, min(p0[1], p1[1])], [max(p0[0], p1[0]) + 3, max(p0[1], p1[1])]])
        for txt, t_obj, tbb in collected:
            if t_obj.axes is ax and tbb.shrunk(0.98, 0.96).overlaps(wbb):
                overlaps.append(f"WHISKER_OVERLAP('{txt}' vs '{label}')")

    if clips or overlaps:
        raise AssertionError(f"Layout collision check failed:\nClips: {clips[:6]}\nOverlaps: {overlaps[:10]}")


def plot_panel(ax, sub: pd.DataFrame, xlabel: str, x_ticks: list[float], x_lim: tuple[float, float], is_conversion: bool = False):
    """Plot horizontal forest rows cleanly; conversion groups 6m/12m/24m with horizon separators."""
    ci_boxes = []
    if not is_conversion:
        sub_ord = sub.iloc[::-1].reset_index(drop=True)
        y_top = float(len(sub_ord) - 0.5)
        y_bot = -0.5
        yticks, ylabels = [], []
        for yi, (_, r) in enumerate(sub_ord.iterrows()):
            if yi % 2 == 0:
                ax.axhspan(yi - 0.5, yi + 0.5, color=BAND_GRAY, zorder=0)
            sig = bool(r["holm_sig_p05"])
            col = SIG_BLUE if sig else NS_GRAY
            ax.errorbar(
                r["delta"], yi,
                xerr=[[r["delta"] - r["ci_lo"]], [r["ci_hi"] - r["delta"]]],
                fmt="s", ms=4.0, color=col, ecolor=col, elinewidth=1.0, capsize=0, zorder=3,
            )
            lbl_short = CONTRAST_LABELS[r["contrast"]]
            ci_boxes.append((ax, r["ci_lo"], r["ci_hi"], yi, lbl_short))
            p_str = f"{fmt_p(r['p_perm'])} / {fmt_p(r['holm_p'])}"
            ax.annotate(
                p_str, xy=(1.03, yi), xycoords=("axes fraction", "data"),
                va="center", ha="left", fontsize=6.5, family="monospace",
                color="#111111" if sig else "#555555",
                fontweight="bold" if sig else "normal",
                annotation_clip=False,
            )
            yticks.append(yi)
            ylabels.append(lbl_short)
    else:
        # 18 rows organized top-to-bottom as 6m -> 12m -> 24m with horizon subheader rows
        horizons = [("6-month", "@6m"), ("12-month", "@12m"), ("24-month", "@24m")]
        row_step = 0.96
        grp_header_step = 0.95
        sep_gap = 0.45
        entries = []
        hdr_rows = []
        sep_ys = []
        y_cursor = 0.0
        for g_idx, (h_lbl, h_tok) in enumerate(horizons):
            if g_idx > 0:
                sep_ys.append(y_cursor + row_step * 0.5 - sep_gap * 0.5)
                y_cursor -= sep_gap
            hdr_rows.append((h_lbl, y_cursor))
            y_cursor -= grp_header_step
            g_rows = sub[sub["contrast"].str.contains(h_tok, regex=False)].reset_index(drop=True)
            assert len(g_rows) == 6
            for _, r in g_rows.iterrows():
                entries.append((y_cursor, r))
                y_cursor -= row_step

        min_y = min(y for y, _ in entries)
        shift = -min_y
        entries = [(y + shift, r) for y, r in entries]
        hdr_rows = [(lbl, hy + shift) for lbl, hy in hdr_rows]
        sep_ys = [sy + shift for sy in sep_ys]

        y_top = max(hy for _, hy in hdr_rows) + 0.55
        y_bot = min(y for y, _ in entries) - 0.55
        yticks, ylabels = [], []
        for idx, (yi, r) in enumerate(entries):
            if idx % 2 == 0:
                ax.axhspan(yi - 0.45, yi + 0.45, color=BAND_GRAY, zorder=0)
            sig = bool(r["holm_sig_p05"])
            col = SIG_BLUE if sig else NS_GRAY
            ax.errorbar(
                r["delta"], yi,
                xerr=[[r["delta"] - r["ci_lo"]], [r["ci_hi"] - r["delta"]]],
                fmt="s", ms=4.0, color=col, ecolor=col, elinewidth=1.0, capsize=0, zorder=3,
            )
            lbl_short = CONTRAST_LABELS[r["contrast"]]
            ci_boxes.append((ax, r["ci_lo"], r["ci_hi"], yi, lbl_short))
            p_str = f"{fmt_p(r['p_perm'])} / {fmt_p(r['holm_p'])}"
            ax.annotate(
                p_str, xy=(1.03, yi), xycoords=("axes fraction", "data"),
                va="center", ha="left", fontsize=6.5, family="monospace",
                color="#111111" if sig else "#555555",
                fontweight="bold" if sig else "normal",
                annotation_clip=False,
            )
            yticks.append(yi)
            ylabels.append(lbl_short)

        for sy in sep_ys:
            ax.axhline(sy, color="#C0C0C0", lw=0.6, ls="-", zorder=1)
        for h_lbl, hy in hdr_rows:
            ax.annotate(
                h_lbl, xy=(-0.03, hy), xycoords=("axes fraction", "data"),
                va="center", ha="right", fontsize=6.8, fontweight="bold", color="#111111",
                annotation_clip=False,
            )

    ax.axvline(0.0, color="#333333", ls="--", lw=0.8, zorder=1)
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=7.0, ha="right")
    ax.set_ylim(y_bot, y_top)
    ax.set_xlim(x_lim)
    ax.set_xticks(x_ticks)
    ax.tick_params(axis="x", labelsize=7.0)
    ax.set_xlabel(xlabel, fontsize=8.0, labelpad=3)
    ax.grid(False)

    ax.annotate(
        "p / p_Holm", xy=(1.03, 1.005), xycoords=("axes fraction", "axes fraction"),
        va="bottom", ha="left", fontsize=6.5, fontweight="bold", family="monospace",
        color="#222222", annotation_clip=False,
    )
    return ci_boxes


def main():
    setup_fonts()
    ssot = load_e00f_ssot()
    df = pd.read_csv(E00F_RESULTS / "paired_contrasts_holm_final.csv")
    assert len(df) == 47, f"Expected 47 contrast rows, got {len(df)}"
    for a, b in zip(df["delta"].values, [x["delta"] for x in ssot["multiplicity_and_consistency"]]):
        assert_close_ssot("Fig11_holm_delta", a, b, 1e-4)

    # Verify all contrast labels mapped cleanly and <= 38 chars
    for c in df["contrast"]:
        assert c in CONTRAST_LABELS, f"Unmapped contrast string: {c}"
        assert len(CONTRAST_LABELS[c]) <= 38, f"Label too long ({len(CONTRAST_LABELS[c])}): {CONTRAST_LABELS[c]}"

    fig = plt.figure(figsize=(7.2, 8.6), dpi=300)

    # Explicit non-overlapping layout coordinates for 7.2 x 8.6 in (height ratio ~ 6:9 between top and bottom rows)
    # Left col: y-labels end at xa0, plot axes [xa0, xa0+w], p/p_Holm ends around xa0+w+0.125
    w_ax = 0.150
    col_a_x = 0.214
    col_b_x = 0.720
    top_y, top_h = 0.625, 0.300     # ~2.58 in tall (ratio 6)
    bot_y, bot_h = 0.085, 0.450     # ~3.87 in tall (ratio 9; 2.58:3.87 == 6:9.0)

    ax_a = fig.add_axes([col_a_x, top_y, w_ax, top_h])
    ax_b = fig.add_axes([col_b_x, top_y, w_ax, top_h])
    ax_c = fig.add_axes([col_a_x, bot_y, w_ax, bot_h])
    ax_d = fig.add_axes([col_b_x, bot_y, w_ax, bot_h])

    specs = [
        (ax_a, "a", "staging", "Staging (m=6): Delta Macro-F1",
         "Delta Macro-F1 (variant - reference)", [-0.04, 0.00, 0.05, 0.10], (-0.045, 0.125), False, 0.012),
        (ax_b, "b", "forecasting", "Forecasting (m=13): Delta MAE",
         "Delta MAE (variant - reference)", [-0.8, -0.4, 0.0], (-0.88, 0.12), False, 0.515),
        (ax_c, "c", "conversion", "Conversion (m=18): Delta AUROC",
         "Delta AUROC (variant - baseline)", [0.0, 0.2, 0.4], (-0.15, 0.46), True, 0.012),
        (ax_d, "d", "sequence", "Sequence windows (m=10): Delta accuracy (pp)",
         "Delta accuracy, pp (variant - reference)", [-4.0, 0.0, 4.0, 8.0], (-4.2, 10.2), False, 0.515),
    ]

    extra_texts = []
    all_ci_boxes = []
    for ax, letter, fk, title_txt, xlabel, xticks, xlim, is_conv, lbl_x in specs:
        sub = df[df["family"] == fk].copy()
        all_ci_boxes.extend(plot_panel(ax, sub, xlabel, xticks, xlim, is_conversion=is_conv))

        # Panel letter outside top-left & title aligned with letter strictly above p / p_Holm
        ax_box = ax.get_position()
        t_let = fig.text(lbl_x, ax_box.y1 + 0.025, letter, fontsize=9.0, fontweight="bold", ha="left", va="bottom", color="#000000")
        t_tit = fig.text(lbl_x + 0.018, ax_box.y1 + 0.025, title_txt, fontsize=8.0, fontweight="bold", ha="left", va="bottom", color="#111111")
        extra_texts.extend([t_let, t_tit])

    # Single shared legend centered at the bottom below the figure
    leg_handles = [
        Line2D([0], [0], marker="s", color="w", markerfacecolor=SIG_BLUE, markersize=5.5, label="Blue: p_Holm < 0.05"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=NS_GRAY, markersize=5.5, label="Gray: n.s."),
    ]
    leg = fig.legend(
        handles=leg_handles, loc="lower center", bbox_to_anchor=(0.50, 0.010),
        ncol=2, frameon=False, fontsize=7.5, handletextpad=0.3, columnspacing=1.5,
    )
    extra_texts.extend(leg.get_texts())

    check_all_text_overlaps(fig, extra_texts=extra_texts, ci_boxes=all_ci_boxes)
    print("[LAYOUT OK] Zero text overlaps and zero figure-edge clipping across all 47 rows.")

    pdf_path = OUT_DIR / "Fig11.pdf"
    png_path = OUT_DIR / "Fig11.png"
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=300)
    plt.close(fig)

    PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(pdf_path, PAPER_FIG_DIR / "Fig11.pdf")
    print(f"[SAVED] {pdf_path}, {png_path}, and copied to {PAPER_FIG_DIR / 'Fig11.pdf'}")


if __name__ == "__main__":
    main()
