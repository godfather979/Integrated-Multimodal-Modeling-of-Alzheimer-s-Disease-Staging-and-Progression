"""
Fig. 15: Enrollment-cohort confirmation (train on ADNI1/ADNIGO, test once on ADNI2/ADNI3).
a) Staging Macro-F1 (C1) across T2b, T3, T4 with replication badges above and ECE row below x-ticks
b) Normalized gain (C2 & C3) forest plot grouped into C2 and C3 with external Replicates column
c) Cohort composition (Dev ADNI1/GO vs Conf ADNI2/3) horizontal grouped bars

Outputs: Fig15.pdf (vector, embedded TrueType fonts), Fig15.png (300 dpi), caption.tex,
and copies Fig15.pdf + Fig15.png to paper/figures/.
"""
from __future__ import annotations
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _fig_style import (
    load_e00f_ssot, assert_close_ssot, E00F_RESULTS, E09_RESULTS, ROOT_DIR,
    COL_CN, COL_AD,
)

OUT_DIR = Path(__file__).resolve().parent
PAPER_FIG_DIR = ROOT_DIR / "paper" / "figures"

SIG_GREEN = "#009E73"
FAIL_RED = "#C0392B"
FAIL_BAND = "#FBE3E0"
GRID_GRAY = "#E5E5E5"

# Full mapping from registry contrast keys to concise Panel b y-axis labels
CONTRAST_MAP = {
    "MMSE@12m vs Persistence": "MMSE 12m",
    "MMSE@24m vs Persistence": "MMSE 24m",
    "TOTSCORE@12m vs Persistence": "ADAS11 12m",
    "TOTSCORE@24m vs Persistence": "ADAS11 24m",
    "Primary: AD-only (MCI) @12m vs Stage+MMSE_LogReg": "MCI 12m vs Stg+MMSE",
    "Primary: AD-only (MCI) @12m vs Stage_only_LogReg": "MCI 12m vs Stg-only",
    "Primary: AD-only (MCI) @24m vs Stage+MMSE_LogReg": "MCI 24m vs Stg+MMSE",
    "Primary: AD-only (MCI) @24m vs Stage_only_LogReg": "MCI 24m vs Stg-only",
}


def setup_fonts():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7.0,
        "axes.labelsize": 7.5,
        "axes.titlesize": 8.0,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 7.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2.2,
        "ytick.major.size": 2.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def check_collisions(fig, bar_patches, ci_whiskers, ax_b_xlim):
    """Assert zero text-text, text-bar, text-whisker, or figure-edge collisions + unclipped CI whiskers."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_bb = fig.get_window_extent(renderer=renderer)

    seen = set()
    texts = []

    def add_t(t, ax_ref=None, kind="txt"):
        if id(t) in seen:
            return
        s = t.get_text().strip()
        if not s:
            return
        seen.add(id(t))
        texts.append((kind, s.replace("\n", " "), t, ax_ref or t.axes, t.get_window_extent(renderer=renderer)))

    for t in fig.texts:
        if t.get_visible():
            add_t(t, None, "fig")
    for ax in fig.axes:
        for t in list(ax.texts) + list(ax.get_xticklabels()) + list(ax.get_yticklabels()) + [ax.xaxis.label, ax.yaxis.label, ax.title]:
            if t.get_visible():
                add_t(t, ax, "ax")
    for leg in fig.legends:
        for t in leg.get_texts():
            add_t(t, None, "leg")

    issues = []
    for kind, s, _, _, bb in texts:
        if bb.x0 < fig_bb.x0 + 0.5 or bb.x1 > fig_bb.x1 - 0.5 or bb.y0 < fig_bb.y0 + 0.5 or bb.y1 > fig_bb.y1 - 0.5:
            issues.append(f"CLIP({kind}: '{s}' {tuple(round(v, 1) for v in bb.bounds)} vs {tuple(round(v, 1) for v in fig_bb.bounds)})")

    for i in range(len(texts)):
        _, s1, _, _, b1 = texts[i]
        b1s = b1.shrunk(0.98, 0.96)
        for j in range(i + 1, len(texts)):
            _, s2, _, _, b2 = texts[j]
            b2s = b2.shrunk(0.98, 0.96)
            if b1s.overlaps(b2s):
                issues.append(f"TEXT_OVERLAP('{s1}' vs '{s2}')")

    # Axes outer bboxes (frame only) must not overlap across the 3 panels
    ax_bbs = [ax.get_window_extent(renderer=renderer) for ax in fig.axes]
    for i in range(len(ax_bbs)):
        for j in range(i + 1, len(ax_bbs)):
            if ax_bbs[i].overlaps(ax_bbs[j]):
                issues.append(f"AXES_OVERLAP(ax{i} vs ax{j})")

    # Check every bar patch vs axis texts
    for ax, rect, tag in bar_patches:
        rbb = rect.get_window_extent(renderer=renderer)
        # Clip vertical bar bottom to ax's y0 so truncated y=0.50 doesn't flag x-ticks
        ax_bb = ax.get_window_extent(renderer=renderer)
        rbb_vis = Bbox([[max(rbb.x0, ax_bb.x0), max(rbb.y0, ax_bb.y0)],
                        [min(rbb.x1, ax_bb.x1), min(rbb.y1, ax_bb.y1)]])
        for _, s, t, tax, tbb in texts:
            if tax is ax and tbb.shrunk(0.98, 0.96).overlaps(rbb_vis):
                issues.append(f"BAR_OVERLAP('{s}' vs {tag})")

    # Check every CI whisker lies strictly inside ax_b_xlim and doesn't overlap text
    xlo_b, xhi_b = ax_b_xlim
    for ax, lo, hi, y_pos, tag in ci_whiskers:
        assert lo >= xlo_b and hi <= xhi_b, f"CI whisker out of bounds [{lo}, {hi}] vs {ax_b_xlim} ({tag})"
        p0 = ax.transData.transform((lo, y_pos))
        p1 = ax.transData.transform((hi, y_pos))
        wbb = Bbox([[p0[0] - 2.0, p0[1] - 2.5], [p1[0] + 2.0, p1[1] + 2.5]])
        for _, s, t, tax, tbb in texts:
            if tax is ax and tbb.shrunk(0.98, 0.96).overlaps(wbb):
                issues.append(f"WHISKER_OVERLAP('{s}' vs {tag})")

    return issues


def main():
    setup_fonts()
    ssot = load_e00f_ssot()
    e09_st = pd.read_csv(E09_RESULTS / "e09_staging.csv").set_index("tier")
    e09_m8 = pd.read_csv(E09_RESULTS / "e09_confirmation_holm_m8.csv").set_index("contrast")
    e09_sh = pd.read_csv(E09_RESULTS / "phase_distribution_shift.csv").set_index("cohort_slice")
    e09_rep = pd.read_csv(E09_RESULTS / "e09_replication_summary.csv").set_index("claim_id")
    e00f_st = pd.read_csv(E00F_RESULTS / "model_a_tiers_final.csv").set_index("tier")
    e00f_hm = pd.read_csv(E00F_RESULTS / "paired_contrasts_holm_final.csv").set_index("contrast")

    # Verify exact values against e09_confirmation table & SSOT
    assert_close_ssot("T2b_main_F1", e00f_st.loc["T2b", "tier_specific_macro_f1"], 0.7623, 1e-4)
    assert_close_ssot("T2b_conf_F1", e09_st.loc["T2b", "macro_f1"], 0.7189, 1e-4)
    assert_close_ssot("T3_main_ECE", e00f_st.loc["T3", "tier_specific_ece"], 0.0218, 1e-4)
    assert_close_ssot("T3_conf_ECE", e09_st.loc["T3", "ece"], 0.0387, 1e-4)
    assert_close_ssot("T3_conf_F1", e09_st.loc["T3", "macro_f1"], 0.7174, 1e-4)
    assert_close_ssot("T4_main_F1", e00f_st.loc["T4", "tier_specific_macro_f1"], 0.7907, 1e-4)
    assert_close_ssot("T4_conf_F1", e09_st.loc["T4", "macro_f1"], 0.7160, 1e-4)

    print("=== VERIFIED PLOTTED VALUES (Panel a) ===")
    for t in ["T2b", "T3", "T4"]:
        print(f"  {t}: Main F1={e00f_st.loc[t, 'tier_specific_macro_f1']:.4f} (ECE {e00f_st.loc[t, 'tier_specific_ece']:.4f}) | "
              f"Conf F1={e09_st.loc[t, 'macro_f1']:.4f} (ECE {e09_st.loc[t, 'ece']:.4f})")

    fig = plt.figure(figsize=(7.2, 3.4), dpi=300)
    # Explicit 1 : 1.37 : 1-ish panels with generous inter-panel spacing and margins
    ax_a = fig.add_axes([0.068, 0.245, 0.212, 0.565])
    ax_b = fig.add_axes([0.408, 0.245, 0.238, 0.565])
    ax_c = fig.add_axes([0.804, 0.245, 0.172, 0.565])

    bar_patches = []
    ci_whiskers = []

    # ================= PANEL a: Staging Macro-F1 (C1) =================
    tiers_c1 = ["T2b", "T3", "T4"]
    xa = np.arange(len(tiers_c1), dtype=float)
    w_a = 0.36
    f_vals = [float(e00f_st.loc[t, "tier_specific_macro_f1"]) for t in tiers_c1]
    f_lo = [f_vals[i] - float(e00f_st.loc[t, "ci_lo"]) for i, t in enumerate(tiers_c1)]
    f_hi = [float(e00f_st.loc[t, "ci_hi"]) - f_vals[i] for i, t in enumerate(tiers_c1)]
    c_vals = [float(e09_st.loc[t, "macro_f1"]) for t in tiers_c1]
    c_lo = [c_vals[i] - float(e09_st.loc[t, "ci_lo"]) for i, t in enumerate(tiers_c1)]
    c_hi = [float(e09_st.loc[t, "ci_hi"]) - c_vals[i] for i, t in enumerate(tiers_c1)]

    ax_a.yaxis.grid(True, color=GRID_GRAY, linewidth=0.4, zorder=0)
    b1a = ax_a.bar(
        xa - w_a / 2, f_vals, width=w_a, color=COL_CN, edgecolor="#222222", lw=0.6,
        yerr=[f_lo, f_hi], error_kw={"ecolor": "#111111", "lw": 0.8, "capsize": 2.0}, zorder=2,
    )
    b2a = ax_a.bar(
        xa + w_a / 2, c_vals, width=w_a, color=COL_AD, edgecolor="#222222", lw=0.6, hatch="//",
        yerr=[c_lo, c_hi], error_kw={"ecolor": "#111111", "lw": 0.8, "capsize": 2.0}, zorder=2,
    )
    bar_patches.extend([(ax_a, p, "a_main") for p in b1a.patches])
    bar_patches.extend([(ax_a, p, "a_conf") for p in b2a.patches])

    # Replication verdict status row ABOVE plot (read directly from e09_replication_summary.csv)
    c1_rep_map = {
        "T2b": str(e09_rep.loc["C1_T2b", "replicates"]),
        "T3": str(e09_rep.loc["C1_ECE_T3", "replicates"]),
        "T4": str(e09_rep.loc["C1_T4", "replicates"]),
    }
    for xi, t in zip(xa, tiers_c1):
        rep_str = c1_rep_map[t]
        is_yes = rep_str == "Yes"
        col_v = SIG_GREEN if is_yes else FAIL_RED
        sym = "Yes" if is_yes else "No"
        ax_a.annotate(
            sym, xy=(xi, 1.015), xycoords=("data", "axes fraction"),
            ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=col_v,
            bbox={"boxstyle": "round,pad=0.14", "fc": "#E8F7F2" if is_yes else "#FDECEA", "ec": col_v, "lw": 0.5},
            annotation_clip=False,
        )

    # Gray ECE row cleanly below x-tick labels (main | conf in 6 pt, two compact lines per tier)
    ax_a.annotate(
        "ECE\n(M | C)", xy=(-0.54, -0.155), xycoords=("data", "axes fraction"),
        ha="right", va="top", fontsize=5.8, color="#555555", fontweight="bold", annotation_clip=False,
    )
    for xi, t in zip(xa, tiers_c1):
        em = float(e00f_st.loc[t, "tier_specific_ece"])
        ec = float(e09_st.loc[t, "ece"])
        ax_a.annotate(
            f"{em:.3f} |\n{ec:.3f}", xy=(xi, -0.155), xycoords=("data", "axes fraction"),
            ha="center", va="top", fontsize=6.0, color="#555555", annotation_clip=False,
        )

    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(tiers_c1, fontsize=7.5)
    ax_a.set_xlim(-0.55, 2.55)
    ax_a.set_ylim(0.50, 0.85)
    ax_a.set_yticks([0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85])
    ax_a.set_yticklabels([f"{v:.2f}" for v in [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]], fontsize=7.0)
    ax_a.set_ylabel("Macro-F1", fontsize=8.0, labelpad=2)
    ax_a.set_title("Staging Macro-F1 (C1)", fontsize=8.0, fontweight="bold", pad=18)

    # ================= PANEL b: Confirmation of C2 + C3 claims =================
    c_items = [
        ("MMSE@12m vs Persistence", "MMSE@12m vs Persistence", -1.0, 0.25),
        ("MMSE@24m vs Persistence", "MMSE@24m vs Persistence", -1.0, 0.25),
        ("TOTSCORE@12m vs Persistence", "TOTSCORE@12m vs Persistence", -1.0, 0.50),
        ("TOTSCORE@24m vs Persistence", "TOTSCORE@24m vs Persistence", -1.0, 0.50),
        ("Primary: AD-only (MCI) @12m vs Stage+MMSE_LogReg", "Primary AD-only (MCI) @12m vs Stage+MMSE_LogReg", 1.0, 0.25),
        ("Primary: AD-only (MCI) @12m vs Stage_only_LogReg", "Primary AD-only (MCI) @12m vs Stage_only_LogReg", 1.0, 0.45),
        ("Primary: AD-only (MCI) @24m vs Stage+MMSE_LogReg", "Primary AD-only (MCI) @24m vs Stage+MMSE_LogReg", 1.0, 0.25),
        ("Primary: AD-only (MCI) @24m vs Stage_only_LogReg", "Primary AD-only (MCI) @24m vs Stage_only_LogReg", 1.0, 0.45),
    ]

    # Exact y coordinates with generous room above each group for bold headers & separator line
    y_rows = [8.3, 7.3, 6.3, 5.3, 3.1, 2.1, 1.1, 0.1]
    hdr_c2_y = 9.25
    sep_y = 4.55
    hdr_c3_y = 4.00

    all_ci_pts = []
    plotted_b = []
    for yi, (k0, k9, sign, scale) in zip(y_rows, c_items):
        r0 = e00f_hm.loc[k0]
        r9 = e09_m8.loc[k9]
        v0 = sign * float(r0["delta"]) / scale
        lo0 = min(sign * float(r0["ci_lo"]), sign * float(r0["ci_hi"])) / scale
        hi0 = max(sign * float(r0["ci_lo"]), sign * float(r0["ci_hi"])) / scale
        v9 = sign * float(r9["delta"]) / scale
        lo9 = min(sign * float(r9["ci_lo"]), sign * float(r9["ci_hi"])) / scale
        hi9 = max(sign * float(r9["ci_lo"]), sign * float(r9["ci_hi"])) / scale
        rep_ok = bool(r9["replicates"])
        all_ci_pts.extend([lo0, hi0, lo9, hi9])
        plotted_b.append((yi, CONTRAST_MAP[k0], v0, lo0, hi0, v9, lo9, hi9, rep_ok))

    print("=== VERIFIED PLOTTED VALUES (Panel b normalized gain) ===")
    for _, lbl, v0, lo0, hi0, v9, lo9, hi9, ok in plotted_b:
        print(f"  {lbl}: main={v0:.3f} [{lo0:.3f},{hi0:.3f}] | conf={v9:.3f} [{lo9:.3f},{hi9:.3f}] | rep={ok}")

    xmin_raw, xmax_raw = min(all_ci_pts), max(all_ci_pts)
    span_b = xmax_raw - xmin_raw
    x_lim_b = (xmin_raw - 0.12 * span_b, xmax_raw + 0.12 * span_b)

    ax_b.xaxis.grid(True, color=GRID_GRAY, linewidth=0.4, zorder=0)
    ax_b.axvline(0.0, color="#333333", ls="--", lw=0.8, zorder=1)
    ax_b.axhline(sep_y, color="#CCCCCC", ls="-", lw=0.6, zorder=1)

    for yi, lbl, v0, lo0, hi0, v9, lo9, hi9, rep_ok in plotted_b:
        if not rep_ok:
            ax_b.axhspan(yi - 0.42, yi + 0.42, color=FAIL_BAND, zorder=0)
        ax_b.errorbar(
            v0, yi + 0.14, xerr=[[v0 - lo0], [hi0 - v0]],
            fmt="o", ms=3.5, color=COL_CN, ecolor=COL_CN, elinewidth=1.0, capsize=0, zorder=3,
        )
        ax_b.errorbar(
            v9, yi - 0.14, xerr=[[v9 - lo9], [hi9 - v9]],
            fmt="s", ms=3.5, color=COL_AD, ecolor=COL_AD, elinewidth=1.0, capsize=0, zorder=3,
        )
        ci_whiskers.append((ax_b, lo0, hi0, yi + 0.14, f"{lbl}_main"))
        ci_whiskers.append((ax_b, lo9, hi9, yi - 0.14, f"{lbl}_conf"))

        ax_b.annotate(
            "Yes" if rep_ok else "No", xy=(1.03, yi), xycoords=("axes fraction", "data"),
            va="center", ha="left", fontsize=7.0, fontweight="bold",
            color=SIG_GREEN if rep_ok else FAIL_RED, annotation_clip=False,
        )

    ax_b.annotate(
        "C2 Forecast vs persistence", xy=(0.02, hdr_c2_y), xycoords=("axes fraction", "data"),
        va="center", ha="left", fontsize=6.5, fontweight="bold", color="#222222",
        bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.9), zorder=4,
    )
    ax_b.annotate(
        "C3 Conversion AUROC", xy=(0.02, hdr_c3_y), xycoords=("axes fraction", "data"),
        va="center", ha="left", fontsize=6.5, fontweight="bold", color="#222222",
        bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.9), zorder=4,
    )
    ax_b.annotate(
        "Replicates", xy=(1.03, 1.015), xycoords=("axes fraction", "axes fraction"),
        va="bottom", ha="left", fontsize=6.5, fontweight="bold", color="#222222", annotation_clip=False,
    )

    ax_b.set_yticks(y_rows)
    ax_b.set_yticklabels([x[1] for x in plotted_b], fontsize=6.5, ha="right")
    ax_b.set_ylim(-0.45, 9.85)
    ax_b.set_xlim(x_lim_b)
    ax_b.set_xticks([0.0, 0.5, 1.0])
    ax_b.set_xticklabels(["0.0", "0.5", "1.0"], fontsize=7.0)
    ax_b.set_xlabel("Normalized gain (+ = better)", fontsize=8.0, labelpad=3)
    ax_b.set_title("Confirmation of C2 + C3 claims", fontsize=8.0, fontweight="bold", pad=18)

    # ================= PANEL c: Cohort composition =================
    dev_r = e09_sh.loc["Development (ADNI1+GO)"]
    conf_r = e09_sh.loc["Confirmation (ADNI2+3)"]
    comp_items = [
        ("Female", float(dev_r["female_pct"]), float(conf_r["female_pct"])),
        ("Base CN", float(dev_r["bl_CN_pct"]), float(conf_r["bl_CN_pct"])),
        ("Base MCI", float(dev_r["bl_MCI_pct"]), float(conf_r["bl_MCI_pct"])),
        ("CSF observed", float(dev_r["csf_visit_pct"]), float(conf_r["csf_visit_pct"])),
        ("MRI observed", float(dev_r["mri_visit_pct"]), float(conf_r["mri_visit_pct"])),
    ]
    print("=== VERIFIED PLOTTED VALUES (Panel c cohort %) ===")
    for nm, dv, cv in comp_items:
        print(f"  {nm}: Dev={dv:.1f}% | Conf={cv:.1f}%")

    yc = np.arange(len(comp_items), dtype=float)[::-1]  # top-down: Female at top
    bh = 0.36
    dev_vals = [x[1] for x in comp_items]
    conf_vals = [x[2] for x in comp_items]

    ax_c.xaxis.grid(True, color=GRID_GRAY, linewidth=0.4, zorder=0)
    bc1 = ax_c.barh(yc + bh / 2, dev_vals, height=bh, color=COL_CN, edgecolor="#222222", lw=0.6, zorder=2)
    bc2 = ax_c.barh(yc - bh / 2, conf_vals, height=bh, color=COL_AD, edgecolor="#222222", lw=0.6, hatch="//", zorder=2)
    bar_patches.extend([(ax_c, p, "c_dev") for p in bc1.patches])
    bar_patches.extend([(ax_c, p, "c_conf") for p in bc2.patches])

    for yi, dv, cv in zip(yc, dev_vals, conf_vals):
        ax_c.text(dv + 1.5, yi + bh / 2, f"{dv:.1f}", va="center", ha="left", fontsize=6.0, color="#111111")
        ax_c.text(cv + 1.5, yi - bh / 2, f"{cv:.1f}", va="center", ha="left", fontsize=6.0, color="#111111")

    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([x[0] for x in comp_items], fontsize=7.0, ha="right")
    ax_c.set_xlim(0, 100)
    ax_c.set_xticks([0, 20, 40, 60, 80, 100])
    ax_c.set_xticklabels(["0", "20", "40", "60", "80", "100"], fontsize=6.5)
    ax_c.set_xlabel("Percentage of consultations (%)", fontsize=7.5, labelpad=3)
    ax_c.set_title("Cohort composition", fontsize=8.0, fontweight="bold", pad=18)

    # Shared legend centered below all three panels in a single row
    leg_handles = [
        Patch(facecolor=COL_CN, edgecolor="#222222", lw=0.6, label="Main test / Development (ADNI1/GO)"),
        Patch(facecolor=COL_AD, edgecolor="#222222", lw=0.6, hatch="//", label="Confirmation (ADNI2/ADNI3)"),
    ]
    fig.legend(
        handles=leg_handles, loc="lower center", bbox_to_anchor=(0.50, 0.015), ncol=2, frameon=False,
        fontsize=7.5, handlelength=1.5, columnspacing=1.5, handletextpad=0.4,
    )

    # Place bold 10 pt panel letters top-left OUTSIDE each axes, cleanly above titles
    fig.canvas.draw()
    for ax, let, lx in [(ax_a, "a", 0.012), (ax_b, "b", 0.295), (ax_c, "c", 0.725)]:
        bb = ax.get_position()
        fig.text(
            lx, 0.935,
            let, fontsize=10.0, fontweight="bold", ha="left", va="bottom", color="#000000",
        )

    issues = check_collisions(fig, bar_patches, ci_whiskers, x_lim_b)
    if issues:
        print("[COLLISION DIAGNOSTIC]\n" + "\n".join(issues[:20]))
        raise AssertionError(f"Layout collision check failed with {len(issues)} issues")

    print("[LAYOUT OK] Zero text, bar, whisker, or axes overlaps and zero clipping across Fig 15.")
    pdf_path = OUT_DIR / "Fig15.pdf"
    png_path = OUT_DIR / "Fig15.png"
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=300)
    plt.close(fig)

    cap = (
        r"\textbf{Fig. 15} Enrollment-cohort confirmation (train on ADNI1/ADNIGO, test once on ADNI2/ADNI3): "
        r"\textbf{a} Macro-F1 for tiers T2b, T3, and T4 on the main held-out test and ADNI2/3 confirmation cohort "
        r"(95\% CI; truncated $y$-axis from $0.50$; ECE shown below the axis); the C1 claim replicates only for T3 ($\mathrm{ECE} \le 0.05$); "
        r"\textbf{b} normalized gain over persistence (C2) and over stage-based baselines (C3) with 95\% CIs; seven of eight claims replicate, "
        r"and MCI-to-AD 24~m vs.\ Stage+MMSE does not ($p_{\mathrm{Holm}} = 0.413$); "
        r"\textbf{c} demographic and modality-availability composition of the development and confirmation cohorts"
    )
    (OUT_DIR / "caption.tex").write_text(cap + "\n", encoding="utf-8")

    PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(pdf_path, PAPER_FIG_DIR / "Fig15.pdf")
    shutil.copy2(png_path, PAPER_FIG_DIR / "Fig15.png")
    print(f"[SAVED] {pdf_path}, {png_path}, caption.tex, and copied to {PAPER_FIG_DIR}")


if __name__ == "__main__":
    main()
