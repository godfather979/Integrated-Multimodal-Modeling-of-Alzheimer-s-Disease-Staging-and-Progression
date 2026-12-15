"""
Fig. 5: Cross-sectional staging by tier (T1-T4) comparing Main test split and ADNI2/3 confirmation.
a) Macro-F1 with 95% patient-cluster bootstrap CIs (+ masked single-model collapse at T1, T1b)
b) Per-class recall (CN, MCI, AD) across T1b, T2b, T4 (solid=main test split, hatched=confirmation)
c) Expected Calibration Error (ECE) with 0.05 threshold reference line

Outputs ONLY: Fig5.pdf (vector, embedded TrueType fonts) and Fig5.png (300 dpi) alongside make_fig.py.
"""
from __future__ import annotations
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _fig_style import (
    load_e00f_ssot, assert_close_ssot, E00F_RESULTS, E09_RESULTS,
    COL_CN, COL_MCI, COL_AD,
)

OUT_DIR = Path(__file__).resolve().parent
MM_TO_IN = 1.0 / 25.4
FIG_W_IN = 174.0 * MM_TO_IN
FIG_H_IN = 65.0 * MM_TO_IN


def setup_fonts():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.0,
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 8.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "lines.linewidth": 1.0,
        "patch.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def load_data():
    ssot = load_e00f_ssot()
    df_f = pd.read_csv(E00F_RESULTS / "model_a_tiers_final.csv")
    df_c = pd.read_csv(E09_RESULTS / "e09_staging.csv")
    tiers = ["T1", "T1b", "T2a", "T2b", "T3", "T4"]
    df_f = df_f.set_index("tier").loc[tiers].reset_index()
    df_c = df_c.set_index("tier").loc[tiers].reset_index()

    ssot_st = {r["tier"]: r for r in ssot["model_a_tier_specific_test"]}
    for _, r in df_f.iterrows():
        assert_close_ssot(f"Fig5_F1_{r['tier']}", r["tier_specific_macro_f1"], ssot_st[r["tier"]]["tier_specific_macro_f1"], 1e-4)
        assert_close_ssot(f"Fig5_ECE_{r['tier']}", r["tier_specific_ece"], ssot_st[r["tier"]]["tier_specific_ece"], 1e-4)
    return tiers, df_f, df_c


def check_overlaps(fig, marker_pts, bar_patches, line_segs):
    """Assert zero text-text, text-marker, text-bar, text-line, or edge-clip collisions."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_bb = fig.get_window_extent(renderer=renderer)

    seen = set()
    texts = []
    for t in fig.texts:
        if id(t) not in seen and t.get_text().strip():
            seen.add(id(t))
            texts.append((t.get_text().strip(), t, t.get_window_extent(renderer=renderer)))
    for ax in fig.axes:
        for t in list(ax.texts) + list(ax.get_xticklabels()) + list(ax.get_yticklabels()) + [ax.xaxis.label, ax.yaxis.label]:
            if id(t) not in seen and t.get_text().strip():
                seen.add(id(t))
                texts.append((t.get_text().strip(), t, t.get_window_extent(renderer=renderer)))
    for leg in fig.legends:
        for t in leg.get_texts():
            if id(t) not in seen and t.get_text().strip():
                seen.add(id(t))
                texts.append((t.get_text().strip(), t, t.get_window_extent(renderer=renderer)))

    issues = []
    for txt, _, bb in texts:
        if bb.x0 < fig_bb.x0 + 0.5 or bb.x1 > fig_bb.x1 - 0.5 or bb.y0 < fig_bb.y0 + 0.5 or bb.y1 > fig_bb.y1 - 0.5:
            issues.append(f"CLIP('{txt}': {tuple(round(v, 1) for v in bb.bounds)} vs {tuple(round(v, 1) for v in fig_bb.bounds)})")

    for i in range(len(texts)):
        t1, _, b1 = texts[i]
        b1s = b1.shrunk(0.98, 0.96)
        for j in range(i + 1, len(texts)):
            t2, _, b2 = texts[j]
            b2s = b2.shrunk(0.98, 0.96)
            if b1s.overlaps(b2s):
                issues.append(f"TEXT_OVERLAP('{t1}' vs '{t2}')")

    # Text inside axes vs bars
    for ax, rect in bar_patches:
        rbb = rect.get_window_extent(renderer=renderer)
        for txt, t_obj, tbb in texts:
            if t_obj.axes is ax and tbb.shrunk(0.98, 0.96).overlaps(rbb):
                issues.append(f"BAR_OVERLAP('{txt}')")

    # Text inside axes vs markers/points
    for ax, px, py, tag in marker_pts:
        dp = ax.transData.transform((px, py))
        mbb = Bbox([[dp[0] - 4.5, dp[1] - 4.5], [dp[0] + 4.5, dp[1] + 4.5]])
        for txt, t_obj, tbb in texts:
            if t_obj.axes is ax and tbb.shrunk(0.98, 0.96).overlaps(mbb):
                issues.append(f"MARKER_OVERLAP('{txt}' vs {tag})")

    # Text inside axes vs horizontal reference lines
    for ax, lx0, lx1, ly, tag in line_segs:
        p0 = ax.transData.transform((lx0, ly))
        p1 = ax.transData.transform((lx1, ly))
        lbb = Bbox([[min(p0[0], p1[0]), p0[1] - 1.5], [max(p0[0], p1[0]), p0[1] + 1.5]])
        for txt, t_obj, tbb in texts:
            if t_obj.axes is ax and tbb.shrunk(0.98, 0.96).overlaps(lbb):
                issues.append(f"LINE_OVERLAP('{txt}' vs {tag})")

    return issues


def build_figure(tiers, df_f, df_c, cfg):
    fig = plt.figure(figsize=(FIG_W_IN, FIG_H_IN), dpi=300)
    w = cfg["panel_w"]
    gap = cfg["gap"]
    x0 = cfg["left"]
    x1 = x0 + w + gap
    x2 = x1 + w + gap
    y0, h = cfg["bottom"], cfg["height"]

    ax_a = fig.add_axes([x0, y0, w, h])
    ax_b = fig.add_axes([x1, y0, w, h])
    ax_c = fig.add_axes([x2, y0, w, h])

    marker_pts, bar_patches, line_segs = [], [], []
    x = np.arange(len(tiers), dtype=float)

    # --- Panel a: Macro-F1 by tier ---
    ax_a.errorbar(
        x - 0.09, df_f["tier_specific_macro_f1"],
        yerr=[df_f["tier_specific_macro_f1"] - df_f["ci_lo"], df_f["ci_hi"] - df_f["tier_specific_macro_f1"]],
        fmt="o-", color=COL_CN, capsize=2.0, lw=1.1, elinewidth=0.9, ms=4.2, zorder=3,
    )
    ax_a.errorbar(
        x + 0.09, df_c["macro_f1"],
        yerr=[df_c["macro_f1"] - df_c["ci_lo"], df_c["ci_hi"] - df_c["macro_f1"]],
        fmt="s--", color=COL_AD, capsize=2.0, lw=1.1, elinewidth=0.9, ms=4.0, zorder=3,
    )
    # Masked single-model series ONLY at T1 and T1b (indices 0, 1)
    ax_a.plot(
        x[:2], df_f["unified_masked_macro_f1"].iloc[:2],
        "^:", color="#888888", markerfacecolor="white", markeredgecolor="#777777",
        markeredgewidth=0.9, lw=1.0, ms=4.5, zorder=4,
    )
    for xi, vf, vc in zip(x, df_f["tier_specific_macro_f1"], df_c["macro_f1"]):
        marker_pts.append((ax_a, xi - 0.09, vf, f"a_main_{xi}"))
        marker_pts.append((ax_a, xi + 0.09, vc, f"a_conf_{xi}"))
    for xi in [0, 1]:
        marker_pts.append((ax_a, xi, df_f["unified_masked_macro_f1"].iloc[xi], f"a_mask_{xi}"))

    # Value labels at T4 placed clearly to the right of T4 points
    t4_f = float(df_f["tier_specific_macro_f1"].iloc[-1])
    t4_c = float(df_c["macro_f1"].iloc[-1])
    ax_a.text(5.26, t4_f, f"{t4_f:.3f}", va="center", ha="left", fontsize=cfg["t4_fs"], color=COL_CN, fontweight="bold")
    ax_a.text(5.26, t4_c, f"{t4_c:.3f}", va="center", ha="left", fontsize=cfg["t4_fs"], color=COL_AD, fontweight="bold")

    ax_a.set_xticks(x)
    ax_a.set_xticklabels(tiers, fontsize=8.0)
    ax_a.set_xlim(-0.45, cfg["xlim_a_hi"])
    ax_a.set_ylim(0.20, 0.90)
    ax_a.set_yticks([0.2, 0.4, 0.6, 0.8])
    ax_a.set_xlabel("Data tier", fontsize=9.0, labelpad=4)
    ax_a.set_ylabel("Macro-F1", fontsize=9.0, labelpad=3)
    ax_a.grid(False)

    # --- Panel b: Per-class recall at T1b, T2b, T4 ---
    sel = ["T1b", "T2b", "T4"]
    sub_f = df_f.set_index("tier").loc[sel]
    sub_c = df_c.set_index("tier").loc[sel]
    bw = 0.34
    class_step = 0.92
    tier_centers = []
    cls_xticks = []
    cls_xlabels = []
    cur_x = 0.0
    cls_specs = [("CN", "rec_CN", COL_CN), ("MCI", "rec_MCI", COL_MCI), ("AD", "rec_AD", COL_AD)]

    for t_idx, t_nm in enumerate(sel):
        c_start = cur_x
        for k, (cl, colname, color) in enumerate(cls_specs):
            bx = cur_x
            vf = float(sub_f.loc[t_nm, colname])
            vc = float(sub_c.loc[t_nm, colname])
            b1 = ax_b.bar(bx - bw / 2, vf, width=bw, color=color, edgecolor="#222222", lw=0.55)
            b2 = ax_b.bar(bx + bw / 2, vc, width=bw, color=color, edgecolor="#222222", lw=0.55, hatch="///")
            bar_patches.extend([(ax_b, b1.patches[0]), (ax_b, b2.patches[0])])
            cls_xticks.append(bx)
            cls_xlabels.append(cl)
            cur_x += class_step
        c_end = cur_x - class_step
        tier_centers.append((0.5 * (c_start + c_end), t_nm))
        cur_x += 0.55  # gap between tier triplets

    ax_b.set_xticks(cls_xticks)
    ax_b.set_xticklabels(cls_xlabels, fontsize=cfg["cls_fs"])
    ax_b.tick_params(axis="x", pad=2, length=2.0)
    ax_b.set_xlim(-0.62, cur_x - class_step + 0.07)
    ax_b.set_ylim(0.0, 1.05)
    ax_b.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_b.set_ylabel("Recall", fontsize=9.0, labelpad=3)
    ax_b.grid(False)

    # Tier labels cleanly below CN/MCI/AD and "Data tier" label aligned with Panels a & c
    for tx, t_nm in tier_centers:
        ax_b.annotate(
            t_nm, xy=(tx, -0.14), xycoords=("data", "axes fraction"),
            ha="center", va="top", fontsize=8.0, fontweight="bold", color="#222222", annotation_clip=False,
        )
    ax_b.set_xlabel("Data tier", fontsize=9.0, labelpad=15)

    # --- Panel c: ECE by tier ---
    ax_c.axhline(0.05, color="#777777", ls="--", lw=0.9, zorder=1)
    ax_c.plot(x - 0.06, df_f["tier_specific_ece"], "o-", color=COL_CN, lw=1.1, ms=4.2, zorder=3)
    ax_c.plot(x + 0.06, df_c["ece"], "s--", color=COL_AD, lw=1.1, ms=4.0, zorder=3)
    for xi, ef, ec in zip(x, df_f["tier_specific_ece"], df_c["ece"]):
        marker_pts.append((ax_c, xi - 0.06, ef, f"c_main_{xi}"))
        marker_pts.append((ax_c, xi + 0.06, ec, f"c_conf_{xi}"))
    line_segs.append((ax_c, -0.45, cfg["xlim_c_hi"], 0.05, "ece_005"))

    # Place "0.05 threshold" to the right of T4, well clear of T4 markers (0.021 & 0.074)
    ax_c.text(5.40, 0.053, "0.05\nthreshold", va="bottom", ha="left", fontsize=cfg["thr_fs"], color="#555555", linespacing=0.95)
    ax_c.set_xticks(x)
    ax_c.set_xticklabels(tiers, fontsize=8.0)
    ax_c.set_xlim(-0.45, cfg["xlim_c_hi"])
    ax_c.set_ylim(0.0, 0.20)
    ax_c.set_yticks([0.00, 0.05, 0.10, 0.15, 0.20])
    ax_c.set_xlabel("Data tier", fontsize=9.0, labelpad=4)
    ax_c.set_ylabel("Expected calibration error", fontsize=9.0, labelpad=3)
    ax_c.grid(False)

    # Panel letters top-left outside each axes
    for ax, let, lx in [(ax_a, "a", x0 - 0.055), (ax_b, "b", x1 - 0.048), (ax_c, "c", x2 - 0.055)]:
        fig.text(lx, y0 + h + 0.015, let, fontsize=10.0, fontweight="bold", ha="left", va="bottom", color="#000000")

    # Shared single-row legend ABOVE all panels
    leg_handles = [
        Line2D([0], [0], color=COL_CN, ls="-", marker="o", ms=4.5, lw=1.1, label="Main test split (tier-specific models)"),
        Line2D([0], [0], color=COL_AD, ls="--", marker="s", ms=4.2, lw=1.1, label="ADNI2/3 confirmation"),
        Line2D([0], [0], color="#888888", ls=":", marker="^", mfc="white", mec="#777777", mew=0.9, ms=4.5, lw=1.0,
               label="Single model, masked inputs (panel a)"),
        Line2D([0], [0], color="#777777", ls="--", lw=0.9, label="ECE threshold 0.05 (panel c)"),
    ]
    fig.legend(
        handles=leg_handles, loc="upper center", bbox_to_anchor=(0.50, 0.995),
        ncol=4, frameon=False, fontsize=cfg["leg_fs"], handlelength=1.8, columnspacing=0.9, handletextpad=0.35, borderaxespad=0.1,
    )

    return fig, marker_pts, bar_patches, line_segs


def main():
    setup_fonts()
    tiers, df_f, df_c = load_data()

    cfg = {
        "left": 0.068,
        "panel_w": 0.242,
        "gap": 0.095,
        "bottom": 0.225,
        "height": 0.595,
        "xlim_a_hi": 6.45,
        "xlim_c_hi": 6.95,
        "t4_fs": 7.2,
        "cls_fs": 6.6,
        "thr_fs": 7.0,
        "leg_fs": 7.6,
    }

    best = None
    for attempt in range(10):
        fig, mpts, bp, lsegs = build_figure(tiers, df_f, df_c, cfg)
        issues = check_overlaps(fig, mpts, bp, lsegs)
        if not issues:
            best = fig
            print(f"[LAYOUT OK] Attempt {attempt + 1}: 0 overlaps, 0 clipping.")
            break
        print(f"[ATTEMPT {attempt + 1}] {len(issues)} issues: {issues[:5]}")
        if any("CLIP('Main test" in s or "CLIP('ECE threshold" in s or "TEXT_OVERLAP" in s and "ADNI2/3" in s for s in issues):
            cfg["leg_fs"] = max(6.4, cfg["leg_fs"] - 0.4)
        if any("TEXT_OVERLAP('CN'" in s or "TEXT_OVERLAP('MCI'" in s or "TEXT_OVERLAP('AD'" in s for s in issues):
            cfg["cls_fs"] = max(5.8, cfg["cls_fs"] - 0.3)
        if any("LINE_OVERLAP" in s or "MARKER_OVERLAP" in s and "c_" in s for s in issues):
            cfg["xlim_c_hi"] += 0.25
        if any("MARKER_OVERLAP" in s and "a_" in s for s in issues):
            cfg["xlim_a_hi"] += 0.25
        if any("CLIP('0.05" in s for s in issues):
            cfg["gap"] -= 0.004
            cfg["panel_w"] -= 0.004
            cfg["thr_fs"] = max(6.2, cfg["thr_fs"] - 0.3)
        if any("CLIP" in s and "Data tier" in s for s in issues):
            cfg["bottom"] += 0.015
            cfg["height"] -= 0.015
        plt.close(fig)

    if best is None:
        fig, mpts, bp, lsegs = build_figure(tiers, df_f, df_c, cfg)
        issues = check_overlaps(fig, mpts, bp, lsegs)
        raise RuntimeError(f"Unresolved overlaps: {issues}")

    pdf_path = OUT_DIR / "Fig5.pdf"
    png_path = OUT_DIR / "Fig5.png"
    best.savefig(pdf_path, format="pdf")
    best.savefig(png_path, format="png", dpi=300)
    plt.close(best)
    print(f"[SAVED] {pdf_path} & {png_path} ({FIG_W_IN*25.4:.1f} x {FIG_H_IN*25.4:.1f} mm)")


if __name__ == "__main__":
    main()
