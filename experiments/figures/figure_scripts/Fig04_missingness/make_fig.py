"""
Fig. 4: Missingness across 21,055 filtered consultations using corrected E00f parquet.
a) Missing consultations (%) per data layer (sorted least to most missing)
b) Top eight availability patterns across CDR, MMSE, MRI, and CSF
c) MRI and CSF observed rates by baseline diagnosis (95% patient-cluster bootstrap CIs)

Outputs ONLY: Fig4.pdf (vector, embedded TrueType fonts) and Fig4.png (300 dpi).
"""
from __future__ import annotations
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _fig_style import (
    E00F_PARQUET, COL_CN, COL_MCI, COL_AD, COL_TEAL, COL_SKY, COL_DARK,
)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from _common.metrics import cluster_bootstrap_ci

OUT_DIR = Path(__file__).resolve().parent

MM_TO_IN = 1.0 / 25.4
FIG_W_IN = 174.0 * MM_TO_IN
FIG_H_IN = 72.0 * MM_TO_IN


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
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.color": "#444444",
        "ytick.color": "#444444",
        "lines.linewidth": 0.8,
        "patch.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def compute_data():
    df_raw = pd.read_parquet(E00F_PARQUET)
    df = df_raw[(df_raw["exclude_time_axis"] == 0) & df_raw["DIAGNOSIS"].notna()].copy()
    if "MMSCORE" in df.columns:
        df["MMSE"] = df["MMSCORE"].fillna(df["MMSE"])
    N = len(df)
    assert N == 21055, f"Expected 21055 consultations, got {N}"
    assert df["subject_id"].nunique() == 3034, "Expected 3034 participants"

    # Panel a: missing % per layer, sorted least to most missing
    raw_layers = [
        ("Demographics", df["sex"].notna()),
        ("APOE genotype", df["apoe4_count"].notna()),
        ("CDR Global", df["CDGLOBAL"].notna()),
        ("MMSE", df["MMSE"].notna()),
        ("FAQ", df["FAQTOTAL"].notna()),
        ("ADAS-Cog 11", df["TOTSCORE"].notna()),
        ("Structural MRI\n(within 180 days)", df["mri_obs"] == 1),
        ("MoCA", df["MOCA"].notna()),
        ("CSF biomarkers", df["ABETA"].notna()),
    ]
    layer_stats = sorted(
        [(lbl, float((~obs_m).mean() * 100.0)) for lbl, obs_m in raw_layers],
        key=lambda kv: kv[1],
    )
    mod_names = [k for k, _ in layer_stats]
    miss_pcts = [v for _, v in layer_stats]

    # Panel b: top 8 combinations of CDR, MMSE, MRI, CSF
    c_cdr = df["CDGLOBAL"].notna().astype(int)
    c_mmse = df["MMSE"].notna().astype(int)
    c_mri = (df["mri_obs"] == 1).astype(int)
    c_csf = df["ABETA"].notna().astype(int)
    pats = c_cdr.astype(str) + c_mmse.astype(str) + c_mri.astype(str) + c_csf.astype(str)
    vc = pats.value_counts().head(8)
    pat_labels, pat_pcts = [], []
    for code, cnt in vc.items():
        if code == "1111":
            lbl = "All four"
        elif code == "0000":
            lbl = "None of the four"
        else:
            on = [nm for nm, bit in zip(["CDR", "MMSE", "MRI", "CSF"], code) if bit == "1"]
            lbl = " + ".join(on) if len(on) > 1 else f"{on[0]} only"
        pat_labels.append(lbl)
        pat_pcts.append(float(cnt / N * 100.0))

    # Panel c: MRI and CSF observed rates by baseline diagnosis (patient-cluster 95% CI, B=1000, seed=42)
    bl_dx = df.sort_values("visit_month").groupby("subject_id")["DIAGNOSIS"].first()
    df["bl_dx"] = df["subject_id"].map(bl_dx)
    dx_map = [(1, "CN"), (2, "MCI"), (3, "AD")]
    mri_stats, csf_stats = [], []
    for code, lbl in dx_map:
        sub = df[df["bl_dx"] == code]
        sids = sub["subject_id"].values
        y_mri = (sub["mri_obs"] == 1).astype(float).values
        y_csf = sub["ABETA"].notna().astype(float).values
        pm, lm, hm = cluster_bootstrap_ci(sids, lambda idx, y=y_mri: float(np.mean(y[idx])), n_boot=1000, seed=42)
        pc, lc, hc = cluster_bootstrap_ci(sids, lambda idx, y=y_csf: float(np.mean(y[idx])), n_boot=1000, seed=42)
        mri_stats.append((lbl, pm * 100.0, lm * 100.0, hm * 100.0, len(sub)))
        csf_stats.append((lbl, pc * 100.0, lc * 100.0, hc * 100.0, len(sub)))

    # Verify against existing fig4_data.csv if present
    agg_csv = OUT_DIR / "data" / "fig4_data.csv"
    if agg_csv.exists():
        prev = pd.read_csv(agg_csv)
        for lbl, val in zip(["CN", "MCI", "AD"], [x[1] for x in mri_stats]):
            p_old = float(prev.loc[prev["item"] == f"{lbl}_MRI", "pct"].iloc[0])
            if abs(round(val, 2) - p_old) > 0.02:
                print(f"[DIFF] {lbl}_MRI: prev={p_old}, new={val:.2f}")
        for lbl, val in zip(["CN", "MCI", "AD"], [x[1] for x in csf_stats]):
            p_old = float(prev.loc[prev["item"] == f"{lbl}_CSF", "pct"].iloc[0])
            if abs(round(val, 2) - p_old) > 0.02:
                print(f"[DIFF] {lbl}_CSF: prev={p_old}, new={val:.2f}")

    return mod_names, miss_pcts, pat_labels, pat_pcts, mri_stats, csf_stats


def check_layout_overlaps(fig, text_items, bar_items_by_ax, axes):
    """Return list of collision strings (text-text, text-foreign-bar, text-outside-figure)."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_bbox = fig.get_window_extent(renderer=renderer)
    issues = []

    # Filter active non-empty text objects (value labels, tick labels, axis labels, panel letters, legend texts)
    t_boxes = []
    for tag, t in text_items:
        txt = t.get_text()
        if not txt or not txt.strip():
            continue
        bb = t.get_window_extent(renderer=renderer)
        if bb.width <= 0 or bb.height <= 0:
            continue
        # Shrink slightly by 0.5 px to avoid false positives on tight tick/baseline padding
        bb_shrunk = bb.shrunk(0.98, 0.96)
        t_boxes.append((tag, txt.replace("\n", " "), t, bb, bb_shrunk))

        # Check figure boundary clipping (require >= 1 px inside)
        if bb.x0 < fig_bbox.x0 + 0.5 or bb.x1 > fig_bbox.x1 - 0.5 or bb.y0 < fig_bbox.y0 + 0.5 or bb.y1 > fig_bbox.y1 - 0.5:
            issues.append(f"CLIP({tag}: '{txt.replace(chr(10), ' ')}' box=({bb.x0:.1f},{bb.y0:.1f},{bb.x1:.1f},{bb.y1:.1f}) vs fig=({fig_bbox.x0:.1f},{fig_bbox.y0:.1f},{fig_bbox.x1:.1f},{fig_bbox.y1:.1f}))")

    # Text vs Text overlap
    for i in range(len(t_boxes)):
        tag1, txt1, _, _, b1s = t_boxes[i]
        for j in range(i + 1, len(t_boxes)):
            tag2, txt2, _, _, b2s = t_boxes[j]
            if b1s.overlaps(b2s):
                issues.append(f"TEXT_OVERLAP({tag1}:'{txt1}' vs {tag2}:'{txt2}')")

    # Text vs Axes spines (with >= 2 px margin on left/bottom spines)
    for ax_idx, ax in enumerate(axes):
        for sname in ("left", "bottom"):
            sp = ax.spines[sname]
            sbb = sp.get_window_extent(renderer=renderer).expanded(1.0 + 4.0 / max(1.0, sp.get_window_extent(renderer=renderer).width),
                                                                  1.0 + 4.0 / max(1.0, sp.get_window_extent(renderer=renderer).height))
            for tag, txt, t, bb, bbs in t_boxes:
                if t.axes is ax and tag.startswith(f"ax{ax_idx}_val") and bb.overlaps(sbb):
                    issues.append(f"SPINE_OVERLAP({tag}:'{txt}' vs {ax_idx}.{sname})")

    # Text vs Bar patches (every text inside an axes vs all bars in that axes)
    for ax_idx, ax in enumerate(axes):
        bar_rects = bar_items_by_ax[ax_idx]
        for tag, txt, t, bb, bbs in t_boxes:
            if t.axes is ax and tag.startswith(f"ax{ax_idx}_"):
                for k, rect in enumerate(bar_rects):
                    rbb = rect.get_window_extent(renderer=renderer)
                    if bbs.overlaps(rbb):
                        issues.append(f"BAR_OVERLAP({tag}:'{txt}' vs bar#{k})")

    return issues


def build_figure(data, cfg):
    mod_names, miss_pcts, pat_labels, pat_pcts, mri_stats, csf_stats = data
    fig = plt.figure(figsize=(FIG_W_IN, FIG_H_IN), dpi=300)

    # Ratios 1 : 1.15 : 0.9 across the three panels
    w_tot = cfg["w_tot"]
    r_sum = 1.0 + 1.15 + 0.90
    wa = w_tot * (1.00 / r_sum)
    wb = w_tot * (1.15 / r_sum)
    wc = w_tot * (0.90 / r_sum)

    xa = cfg["left_a"]
    xb = xa + wa + cfg["gap_ab"]
    xc = xb + wb + cfg["gap_bc"]
    y0 = cfg["bottom"]
    h = cfg["height"]

    ax_a = fig.add_axes([xa, y0, wa, h])
    ax_b = fig.add_axes([xb, y0, wb, h])
    ax_c = fig.add_axes([xc, y0, wc, h])
    axes = [ax_a, ax_b, ax_c]

    text_items = []
    bar_items_by_ax = {0: [], 1: [], 2: []}

    # --- Panel a ---
    y_a = np.arange(len(mod_names))[::-1]
    bars_a = ax_a.barh(y_a, miss_pcts, height=0.66, color=COL_CN, edgecolor="#222222", lw=0.55)
    bar_items_by_ax[0].extend(bars_a.patches)
    for yi, p in zip(y_a, miss_pcts):
        t = ax_a.text(p + 2.0, yi, f"{p:.1f}%", va="center", ha="left", fontsize=cfg["val_fs_ab"], color="#111111")
        text_items.append(("ax0_val", t))
    ax_a.set_yticks(y_a)
    ax_a.set_yticklabels(mod_names, fontsize=cfg["ytick_fs_a"])
    ax_a.set_xticks([0, 25, 50, 75, 100])
    ax_a.set_xlim(0, cfg["xlim_a"])
    ax_a.set_xlabel("Missing consultations (%)", fontsize=9.0, labelpad=3)
    ax_a.grid(False)
    t_pa = fig.text(cfg["pa_x"], cfg["panel_y"], "a", fontsize=10.0, fontweight="bold", ha="left", va="bottom", color="#000000")
    text_items.append(("panel_a", t_pa))

    # --- Panel b ---
    y_b = np.arange(len(pat_labels))[::-1]
    bars_b = ax_b.barh(y_b, pat_pcts, height=0.66, color=COL_TEAL, edgecolor="#222222", lw=0.55, hatch="///")
    bar_items_by_ax[1].extend(bars_b.patches)
    for yi, p in zip(y_b, pat_pcts):
        t = ax_b.text(p + 1.1, yi, f"{p:.1f}%", va="center", ha="left", fontsize=cfg["val_fs_ab"], color="#111111")
        text_items.append(("ax1_val", t))
    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels(pat_labels, fontsize=cfg["ytick_fs_b"])
    ax_b.set_xticks([0, 15, 30, 45])
    ax_b.set_xlim(0, cfg["xlim_b"])
    ax_b.set_xlabel("Consultations (%)", fontsize=9.0, labelpad=3)
    ax_b.grid(False)
    t_pb = fig.text(cfg["pb_x"], cfg["panel_y"], "b", fontsize=10.0, fontweight="bold", ha="left", va="bottom", color="#000000")
    text_items.append(("panel_b", t_pb))

    # --- Panel c ---
    x_c = np.arange(3)
    w_bar = cfg["w_bar_c"]
    offset = cfg["off_c"]
    m_vals = [x[1] for x in mri_stats]
    m_lo = [x[1] - x[2] for x in mri_stats]
    m_hi = [x[3] - x[1] for x in mri_stats]
    c_vals = [x[1] for x in csf_stats]
    c_lo = [x[1] - x[2] for x in csf_stats]
    c_hi = [x[3] - x[1] for x in csf_stats]

    b_mri = ax_c.bar(
        x_c - offset, m_vals, width=w_bar, color=COL_SKY, edgecolor="#222222", lw=0.55,
        yerr=[m_lo, m_hi], error_kw={"ecolor": "#111111", "lw": 0.7, "capsize": 2.0},
        label="Structural MRI",
    )
    b_csf = ax_c.bar(
        x_c + offset, c_vals, width=w_bar, color=COL_AD, edgecolor="#222222", lw=0.55, hatch="xx",
        yerr=[c_lo, c_hi], error_kw={"ecolor": "#111111", "lw": 0.7, "capsize": 2.0},
        label="CSF biomarkers",
    )
    bar_items_by_ax[2].extend(b_mri.patches)
    bar_items_by_ax[2].extend(b_csf.patches)

    for xc_i, mv, mh, cv, ch in zip(x_c, m_vals, m_hi, c_vals, c_hi):
        tm = ax_c.text(xc_i - offset, mv + mh + 2.2, f"{mv:.1f}%", ha="center", va="bottom", fontsize=cfg["val_fs_c"], color="#111111")
        tc = ax_c.text(xc_i + offset, cv + ch + 2.2, f"{cv:.1f}%", ha="center", va="bottom", fontsize=cfg["val_fs_c"], color="#111111")
        text_items.append(("ax2_val_mri", tm))
        text_items.append(("ax2_val_csf", tc))

    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels(["CN", "MCI", "AD"], fontsize=8.0)
    ax_c.set_yticks([0, 25, 50, 75, 100])
    ax_c.set_xlim(-0.70, 2.55)
    ax_c.set_ylim(0, 100)
    ax_c.set_xlabel("Baseline diagnosis", fontsize=9.0, labelpad=3)
    ax_c.set_ylabel("Observed consultations (%)", fontsize=9.0, labelpad=2)
    ax_c.grid(False)

    leg = ax_c.legend(
        frameon=False, loc="lower right", bbox_to_anchor=(1.02, 1.02),
        ncol=2, fontsize=cfg["leg_fs"], handlelength=1.2, columnspacing=0.8, handletextpad=0.35, borderpad=0.0,
    )
    t_pc = fig.text(cfg["pc_x"], cfg["panel_y"], "c", fontsize=10.0, fontweight="bold", ha="left", va="bottom", color="#000000")
    text_items.append(("panel_c", t_pc))

    fig.canvas.draw()
    for idx, ax in enumerate(axes):
        for tk in ax.get_xticklabels():
            text_items.append((f"ax{idx}_xtick", tk))
        for tk in ax.get_yticklabels():
            text_items.append((f"ax{idx}_ytick", tk))
        text_items.append((f"ax{idx}_xlabel", ax.xaxis.label))
        text_items.append((f"ax{idx}_ylabel", ax.yaxis.label))
    for lt in leg.get_texts():
        text_items.append(("leg_text", lt))

    return fig, axes, text_items, bar_items_by_ax


def main():
    setup_fonts()
    data = compute_data()

    # Iterative overlap-free layout tuning
    cfg = {
        "left_a": 0.162,
        "w_tot": 0.578,
        "gap_ab": 0.162,
        "gap_bc": 0.083,
        "bottom": 0.170,
        "height": 0.650,
        "xlim_a": 115.0,
        "xlim_b": 55.0,
        "val_fs_ab": 8.0,
        "ytick_fs_a": 8.0,
        "ytick_fs_b": 8.0,
        "val_fs_c": 7.5,
        "leg_fs": 8.0,
        "w_bar_c": 0.28,
        "off_c": 0.22,
        "panel_y": 0.915,
        "pa_x": 0.012,
        "pb_x": 0.0,   # computed dynamically below
        "pc_x": 0.0,
    }

    best = None
    for attempt in range(12):
        r_sum = 3.05
        wa = cfg["w_tot"] * (1.00 / r_sum)
        wb = cfg["w_tot"] * (1.15 / r_sum)
        xa = cfg["left_a"]
        xb = xa + wa + cfg["gap_ab"]
        xc = xb + wb + cfg["gap_bc"]
        cfg["pb_x"] = xb - cfg["gap_ab"] + 0.018
        cfg["pc_x"] = xc - cfg["gap_bc"] + 0.010

        fig, axes, text_items, bars = build_figure(data, cfg)
        issues = check_layout_overlaps(fig, text_items, bars, axes)
        if not issues:
            best = (fig, issues)
            print(f"[LAYOUT OK] Attempt {attempt + 1}: 0 overlaps, 0 clipping.")
            break

        print(f"[LAYOUT ATTEMPT {attempt + 1}] {len(issues)} issues: {issues[:4]}")
        # Adjust automatically based on observed collisions
        if any("ax0_ytick" in s for s in issues):
            cfg["left_a"] += 0.015
            cfg["w_tot"] -= 0.015
        if any("ax1_ytick" in s for s in issues) or any("panel_b" in s for s in issues):
            cfg["gap_ab"] += 0.012
            cfg["w_tot"] -= 0.012
        if any("ax2_ylabel" in s for s in issues) or any("panel_c" in s for s in issues):
            cfg["gap_bc"] += 0.008
            cfg["w_tot"] -= 0.008
        if any("ax2_val" in s for s in issues):
            cfg["val_fs_c"] = max(6.2, cfg["val_fs_c"] - 0.3)
            cfg["w_bar_c"] = max(0.24, cfg["w_bar_c"] - 0.02)
            cfg["off_c"] = min(0.24, cfg["off_c"] + 0.01)
        if any("leg_text" in s or "CLIP(leg" in s for s in issues):
            cfg["leg_fs"] = max(7.0, cfg["leg_fs"] - 0.5)
            cfg["height"] = max(0.62, cfg["height"] - 0.02)
        if any("ax0_val" in s or "ax0_xtick" in s for s in issues):
            cfg["xlim_a"] = min(122.0, cfg["xlim_a"] + 3.0)
        if any("ax1_val" in s for s in issues):
            cfg["xlim_b"] = min(60.0, cfg["xlim_b"] + 3.0)
        if any("xlabel" in s for s in issues):
            cfg["bottom"] += 0.015
            cfg["height"] -= 0.015
        plt.close(fig)

    if best is None:
        fig, axes, text_items, bars = build_figure(data, cfg)
        issues = check_layout_overlaps(fig, text_items, bars, axes)
        raise RuntimeError(f"Unresolved layout overlaps: {issues}")

    fig, _ = best
    pdf_path = OUT_DIR / "Fig4.pdf"
    png_path = OUT_DIR / "Fig4.png"
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=300)
    plt.close(fig)
    print(f"[SAVED] {pdf_path} and {png_path} ({FIG_W_IN*25.4:.1f} x {FIG_H_IN*25.4:.1f} mm)")


if __name__ == "__main__":
    main()
