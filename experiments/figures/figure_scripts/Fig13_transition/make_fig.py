"""
Fig. 13: Clean, self-explanatory N1 Diagnostic State-Transition Network (18,009 consecutive pairs, 2,944 participants).
a) Directed transition network (node text includes stay %; opposite-curved worsening/improvement arcs with white-boxed labels + width legend)
b) Two side-by-side 3x3 heatmaps (b1: Observed next-visit mean 7.8 mo; b2: Model estimate for 12 mo) sharing 0-100% colorbar
c) Expected months until first Alzheimer's diagnosis (c1: improvement allowed vs c2: worsening only) by starting stage & APOE e4 status

Outputs ONLY: Fig13.pdf (vector, embedded TrueType fonts) and Fig13.png (300 dpi) alongside make_fig.py.
"""
from __future__ import annotations
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _fig_style import ENET_RESULTS, COL_CN, COL_MCI, COL_AD

OUT_DIR = Path(__file__).resolve().parent
MM_TO_IN = 1.0 / 25.4
FIG_W_IN = 174.0 * MM_TO_IN
FIG_H_IN = 122.0 * MM_TO_IN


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
        "lines.linewidth": 0.9,
        "patch.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def parse_ci(s: str):
    parts = s.strip("[]").split(",")
    return float(parts[0]), float(parts[1])


def arrow_curve_midpoint(x1, y1, x2, y2, rad):
    """Exact quadratic Bezier midpoint of matplotlib arc3(rad) connectionstyle."""
    mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    dx, dy = x2 - x1, y2 - y1
    cx, cy = mx + rad * dy, my - rad * dx
    return 0.25 * x1 + 0.5 * cx + 0.25 * x2, 0.25 * y1 + 0.5 * cy + 0.25 * y2


def check_overlaps(fig, bar_patches, err_pts, node_circles, arrow_sample_pts, edge_label_tags):
    """Programmatic check: zero overlaps across text/text, text/bar, text/whisker, edge-labels/nodes, edge-labels/arrows, and edge clipping."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_bb = fig.get_window_extent(renderer=renderer)

    seen = set()
    texts = []

    def add_t(t, force_ax=None, tag=""):
        if id(t) in seen:
            return
        s = t.get_text().strip()
        if not s:
            return
        seen.add(id(t))
        texts.append((tag or s.replace("\n", " "), s.replace("\n", " "), t, force_ax or t.axes, t.get_window_extent(renderer=renderer)))

    for t in fig.texts:
        if t.get_visible():
            add_t(t)
    for ax in fig.axes:
        if not ax.axison:
            # Still collect visible texts explicitly added to off-axis (like Panel a node/edge/legend texts)
            for t in ax.texts:
                if t.get_visible():
                    add_t(t, ax, tag=edge_label_tags.get(id(t), ""))
            continue
        for t in list(ax.texts) + list(ax.get_xticklabels()) + list(ax.get_yticklabels()) + [ax.xaxis.label, ax.yaxis.label]:
            if t.get_visible():
                add_t(t, ax, tag=edge_label_tags.get(id(t), ""))
        leg = ax.get_legend()
        if leg is not None:
            for t in leg.get_texts():
                add_t(t, None)
    for leg in fig.legends:
        for t in leg.get_texts():
            add_t(t, None)

    issues = []
    for tag, s, _, _, bb in texts:
        if bb.x0 < fig_bb.x0 + 0.5 or bb.x1 > fig_bb.x1 - 0.5 or bb.y0 < fig_bb.y0 + 0.5 or bb.y1 > fig_bb.y1 - 0.5:
            issues.append(f"CLIP('{s}': {tuple(round(v, 1) for v in bb.bounds)} vs {tuple(round(v, 1) for v in fig_bb.bounds)})")

    for i in range(len(texts)):
        tag1, s1, t1, _, b1 = texts[i]
        b1s = b1.shrunk(0.98, 0.96)
        for j in range(i + 1, len(texts)):
            tag2, s2, t2, _, b2 = texts[j]
            b2s = b2.shrunk(0.98, 0.96)
            if b1s.overlaps(b2s):
                issues.append(f"TEXT_OVERLAP('{s1}' vs '{s2}')")

    # Text vs Bars (skip heatmap cell texts and node internal texts)
    for ax, rect in bar_patches:
        rbb = rect.get_window_extent(renderer=renderer)
        for tag, s, t, tax, tbb in texts:
            if tax is ax and tbb.shrunk(0.98, 0.96).overlaps(rbb):
                issues.append(f"BAR_OVERLAP('{s}')")

    # Text vs Errorbar tops/caps
    for ax, px, py, etag in err_pts:
        dp = ax.transData.transform((px, py))
        ebb = Bbox([[dp[0] - 4.0, dp[1] - 2.0], [dp[0] + 4.0, dp[1] + 2.0]])
        for tag, s, t, tax, tbb in texts:
            if tax is ax and tbb.shrunk(0.98, 0.96).overlaps(ebb):
                issues.append(f"ERR_OVERLAP('{s}' vs {etag})")

    # Edge percentage labels vs Node circles & vs Arrow curves
    for tag, s, t, tax, tbb in texts:
        if not tag.startswith("EDGE_"):
            continue
        for cx, cy, r_data, c_ax, n_name in node_circles:
            c0 = c_ax.transData.transform((cx - r_data, cy - r_data))
            c1 = c_ax.transData.transform((cx + r_data, cy + r_data))
            # Exact circle test against bbox corners/center in display coords
            dc = c_ax.transData.transform((cx, cy))
            dr = 0.5 * (c1[0] - c0[0])
            near_x = min(max(dc[0], tbb.x0), tbb.x1)
            near_y = min(max(dc[1], tbb.y0), tbb.y1)
            if (near_x - dc[0]) ** 2 + (near_y - dc[1]) ** 2 < (dr + 1.5) ** 2:
                issues.append(f"NODE_OVERLAP('{s}' vs {n_name})")

        for a_ax, ax_pts in arrow_sample_pts:
            if a_ax is not tax:
                continue
            for px, py in ax_pts:
                dp = a_ax.transData.transform((px, py))
                if tbb.contains(dp[0], dp[1]):
                    issues.append(f"ARROW_OVERLAP('{s}' touches arrow)")
                    break

    return issues


def build_figure(P_emp, P_12m, summ, cfg):
    fig = plt.figure(figsize=(FIG_W_IN, FIG_H_IN), dpi=300)

    # Top row: Panel a (~45% width), Panel b1 & b2 + cbar (~55% width)
    top_y, top_h = 0.585, 0.365
    ax_a = fig.add_axes([0.020, 0.560, 0.425, 0.400])

    hm_w = 0.165
    hm_h = 0.285
    hm_y = 0.605
    ax_b1 = fig.add_axes([0.525, hm_y, hm_w, hm_h])
    ax_b2 = fig.add_axes([0.715, hm_y, hm_w, hm_h])
    cax_b = fig.add_axes([0.900, hm_y, 0.015, hm_h])

    # Bottom row: Panel c across full width (c1, c2 sharing y-axis)
    c_y, c_h = 0.115, 0.310
    c_w = 0.405
    ax_c1 = fig.add_axes([0.095, c_y, c_w, c_h])
    ax_c2 = fig.add_axes([0.555, c_y, c_w, c_h], sharey=ax_c1)

    states = ["CN", "MCI", "AD"]
    cols_dx = {"CN": COL_CN, "MCI": COL_MCI, "AD": COL_AD}
    txt_dx = {"CN": "white", "MCI": "#111111", "AD": "white"}

    bar_patches = []
    err_pts = []
    node_circles = []
    arrow_sample_pts = []
    edge_label_tags = {}

    # ================= PANEL a: Network =================
    ax_a.set_xlim(-1.54, 1.54)
    ax_a.set_ylim(-1.30, 1.12)
    ax_a.set_aspect("equal", adjustable="box")
    ax_a.axis("off")

    pos = {"CN": (-0.98, 0.58), "MCI": (0.98, 0.58), "AD": (0.0, -0.64)}
    node_r = 0.40

    # Nodes with bold label + "stays: XX.X%"
    for i, s in enumerate(states):
        nx, ny = pos[s]
        circ = patches.Circle((nx, ny), radius=node_r, facecolor=cols_dx[s], edgecolor="#111111", lw=0.9, zorder=5)
        ax_a.add_patch(circ)
        node_circles.append((nx, ny, node_r, ax_a, s))
        stay_pct = P_emp[i, i] * 100.0
        ax_a.text(
            nx, ny, f"{s}\nstays: {stay_pct:.1f}%",
            ha="center", va="center", fontsize=cfg["node_fs"], fontweight="bold",
            color=txt_dx[s], zorder=6, linespacing=1.15,
        )

    # Arrows: rad = -0.22 curves to the LEFT of (dx, dy), which is (-uy, ux):
    #   CN->MCI (solid, 4.9%) & MCI->AD (solid, 9.2%) & AD->CN (dashed, 1.1%) curve OUTSIDE
    #   MCI->CN (dashed, 4.1%) & AD->MCI (dashed, 8.3%) & CN->AD (solid, 0.6%) curve INSIDE
    drawn_edges = []

    for i, fi in enumerate(states):
        for j, tj in enumerate(states):
            if i == j:
                continue
            p = P_emp[i, j]
            x1, y1 = pos[fi]
            x2, y2 = pos[tj]
            is_worse = j > i  # CN->MCI, CN->AD, MCI->AD
            is_outer = (fi, tj) in {("CN", "MCI"), ("MCI", "AD"), ("AD", "CN")}
            rad_edge = -0.24 if is_outer else -0.12
            color = "#333333" if is_worse else "#888888"
            ls = "-" if is_worse else "--"
            lw = max(0.65, p * 23.0)

            vec_x, vec_y = x2 - x1, y2 - y1
            dist = np.hypot(vec_x, vec_y)
            ux, uy = vec_x / dist, vec_y / dist
            # (-uy, ux) points strictly to the curve side (LEFT of vector for rad < 0)
            lx_n, ly_n = -uy, ux
            sx, sy = x1 + (node_r + 0.03) * (0.94 * ux + 0.28 * lx_n), y1 + (node_r + 0.03) * (0.94 * uy + 0.28 * ly_n)
            ex, ey = x2 - (node_r + 0.04) * (0.94 * ux - 0.28 * lx_n), y2 - (node_r + 0.04) * (0.94 * uy - 0.28 * ly_n)

            arr = patches.FancyArrowPatch(
                (sx, sy), (ex, ey),
                connectionstyle=f"arc3,rad={rad_edge}",
                arrowstyle="-|>,head_length=4.5,head_width=2.6",
                lw=lw, ls=ls, color=color, zorder=3,
            )
            ax_a.add_patch(arr)
            drawn_edges.append((fi, tj, p, is_worse, sx, sy, ex, ey, arr))

    # Draw once so FancyArrowPatch computes exact path in data space for placement & collision checks
    fig.canvas.draw()
    edge_curves = []
    for fi, tj, p, is_worse, sx, sy, ex, ey, arr in drawn_edges:
        pv = arr.get_path().vertices
        p0, pc, p2 = pv[0], pv[1], pv[2]
        ts = np.linspace(0.05, 0.95, 31)
        pts = [tuple((1 - t) ** 2 * p0 + 2 * (1 - t) * t * pc + t ** 2 * p2) for t in ts]
        arrow_sample_pts.append((ax_a, pts))
        edge_curves.append((fi, tj, p, is_worse, sx, sy, ex, ey, pts))

    # Place each percentage pill strictly on its curve's normal side with zero node/arrow/label collision
    placed_bbs = []
    renderer = fig.canvas.get_renderer()
    all_pts_flat = [pt for _, _, _, _, _, _, _, _, pts in edge_curves for pt in pts]
    # Sort so MCI->CN places cleanly under top inner arc first, then lower-left CN->AD & lower-right AD->MCI
    order_pref = {("CN", "MCI"): 0, ("MCI", "AD"): 1, ("AD", "CN"): 2, ("MCI", "CN"): 3, ("CN", "AD"): 4, ("AD", "MCI"): 5}
    edge_curves.sort(key=lambda ec: order_pref[(ec[0], ec[1])])

    for fi, tj, p, is_worse, sx, sy, ex, ey, pts in edge_curves:
        cmx, cmy = 0.5 * (sx + ex), 0.5 * (sy + ey)
        mid_pt = pts[len(pts) // 2]
        vx, vy = mid_pt[0] - cmx, mid_pt[1] - cmy
        vnorm = max(np.hypot(vx, vy), 1e-6)
        ux_n, uy_n = vx / vnorm, vy / vnorm

        # Search along t near midpoint and normal offset for zero collision & unambiguous visual pairing
        best_pos = None
        best_score = 1e9
        for idx_t in [15, 14, 16, 13, 17, 12, 18]:
            bx, by = pts[idx_t]
            for off in [0.14, 0.16, 0.19, 0.22, 0.25, 0.28, 0.32, 0.36]:
                cand_x, cand_y = bx + off * ux_n, by + off * uy_n
                t_tmp = ax_a.text(
                    cand_x, cand_y, f"{p*100:.1f}%", ha="center", va="center",
                    fontsize=cfg["edge_fs"], fontweight="bold" if is_worse else "normal",
                    bbox={"boxstyle": "round,pad=0.05", "fc": "white", "ec": "none"},
                )
                fig.canvas.draw()
                tbb = t_tmp.get_window_extent(renderer=renderer)
                t_tmp.remove()

                # Reject if touching any node circle, any arrow point, or any placed label
                bad = False
                for ncx, ncy, nr, _, _ in node_circles:
                    c0 = ax_a.transData.transform((ncx - nr, ncy - nr))
                    c1 = ax_a.transData.transform((ncx + nr, ncy + nr))
                    dc = ax_a.transData.transform((ncx, ncy))
                    dr = 0.5 * (c1[0] - c0[0])
                    nx_p = min(max(dc[0], tbb.x0), tbb.x1)
                    ny_p = min(max(dc[1], tbb.y0), tbb.y1)
                    if (nx_p - dc[0]) ** 2 + (ny_p - dc[1]) ** 2 < (dr + 3.0) ** 2:
                        bad = True
                        break
                if bad:
                    continue
                tbb_pad = tbb.expanded(1.02, 1.03)
                for px, py in all_pts_flat:
                    dp = ax_a.transData.transform((px, py))
                    if tbb_pad.contains(dp[0], dp[1]):
                        bad = True
                        break
                if bad:
                    continue
                for obb in placed_bbs:
                    if tbb_pad.overlaps(obb):
                        bad = True
                        break
                if bad:
                    continue

                score = abs(idx_t - 15) * 0.08 + off
                if score < best_score:
                    best_score = score
                    best_pos = (cand_x, cand_y, tbb)

        lx, ly, final_bb = best_pos if best_pos is not None else (mid_pt[0] + 0.25 * ux_n, mid_pt[1] + 0.25 * uy_n, None)
        if final_bb is not None:
            placed_bbs.append(final_bb)

        tl = ax_a.text(
            lx, ly, f"{p*100:.1f}%", ha="center", va="center",
            fontsize=cfg["edge_fs"], fontweight="bold" if is_worse else "normal",
            color="#111111" if is_worse else "#555555",
            bbox={"boxstyle": "round,pad=0.05", "fc": "white", "ec": "none", "alpha": 0.92},
            zorder=4,
        )
        edge_label_tags[id(tl)] = f"EDGE_{fi}_{tj}"

    # Compact legend of 2 example arrow widths (1% vs 10%) cleanly placed below AD node
    arr_leg1 = patches.FancyArrowPatch(
        (-0.88, -1.16), (-0.56, -1.16),
        arrowstyle="-|>,head_length=3.5,head_width=2.2", lw=max(0.65, 0.01 * 23.0), color="#333333",
    )
    ax_a.add_patch(arr_leg1)
    ax_a.text(-0.52, -1.16, "1%", va="center", ha="left", fontsize=7.5, color="#222222")
    arr_leg2 = patches.FancyArrowPatch(
        (-0.18, -1.16), (0.16, -1.16),
        arrowstyle="-|>,head_length=4.0,head_width=2.5", lw=max(0.65, 0.10 * 23.0), color="#333333",
    )
    ax_a.add_patch(arr_leg2)
    ax_a.text(0.20, -1.16, "10% transition prob.", va="center", ha="left", fontsize=7.5, color="#222222")

    fig.text(
        0.025, 0.515,
        "Arrow width = probability of moving to that stage at the next visit. Solid = worsening, dashed = improvement.",
        ha="left", va="bottom", fontsize=7.2, color="#333333",
    )

    # ================= PANEL b: Two side-by-side 3x3 heatmaps =================
    for b_idx, (ax_b, mat, hdr_txt, show_y) in enumerate([
        (ax_b1, P_emp * 100.0, "Observed (next visit,\nmean 7.8 months)", True),
        (ax_b2, P_12m * 100.0, "Model estimate\nfor 12 months", False),
    ]):
        im = ax_b.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=100.0, aspect="equal")
        for i in range(3):
            for j in range(3):
                val = mat[i, j]
                ax_b.text(
                    j, i, f"{val:.1f}%", ha="center", va="center",
                    fontsize=7.8, fontweight="bold" if i == j else "normal",
                    color="white" if val > 50.0 else "#111111",
                )
        ax_b.set_xticks([0, 1, 2])
        ax_b.set_xticklabels(states, fontsize=8.0)
        ax_b.set_yticks([0, 1, 2])
        if show_y:
            ax_b.set_yticklabels(states, fontsize=8.0)
            ax_b.set_ylabel("Current stage", fontsize=9.0, labelpad=3)
        else:
            ax_b.set_yticklabels([])
            ax_b.tick_params(axis="y", length=0)
        ax_b.set_xlabel("Next stage", fontsize=9.0, labelpad=3)
        ax_b.spines["top"].set_visible(True)
        ax_b.spines["right"].set_visible(True)
        ax_b.text(0.5, 1.04, hdr_txt, transform=ax_b.transAxes, ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#111111")

    cbar = fig.colorbar(im, cax=cax_b)
    cbar.set_ticks([0, 25, 50, 75, 100])
    cbar.set_ticklabels(["0%", "25%", "50%", "75%", "100%"])
    cbar.ax.tick_params(labelsize=7.5, width=0.5, length=2.0)

    # ================= PANEL c: Expected months until first AD (c1 & c2) =================
    st_keys = ["APOE_e4_noncarrier (e4=0, genotyped)", "APOE_e4_carrier (e4>=1, genotyped)"]
    c_specs = [
        (ax_c1, "If patients can improve between visits",
         [("months_to_AD_from_CN_rev_allowed", "months_to_AD_from_CN_rev_ci"),
          ("months_to_AD_from_MCI_rev_allowed", "months_to_AD_from_MCI_rev_ci")], True),
        (ax_c2, "If improvement is ignored (worsening only)",
         [("months_to_AD_from_CN_no_rev", "months_to_AD_from_CN_no_rev_ci"),
          ("months_to_AD_from_MCI_no_rev", "months_to_AD_from_MCI_no_rev_ci")], False),
    ]
    xc = np.arange(2, dtype=float)
    bw = 0.32
    for ax_c, sub_title, col_pairs, show_ylab in c_specs:
        for si, (sk, col, ht) in enumerate([(st_keys[0], COL_CN, ""), (st_keys[1], COL_AD, "///")]):
            row = summ.loc[sk]
            vals, elo, ehi = [], [], []
            for vc, cc in col_pairs:
                v = float(row[vc])
                lo, hi = parse_ci(row[cc])
                vals.append(v)
                elo.append(v - lo)
                ehi.append(hi - v)
            bx = xc + (si - 0.5) * bw
            bres = ax_c.bar(
                bx, vals, width=bw, color=col, edgecolor="#222222", lw=0.6, hatch=ht,
                yerr=[elo, ehi], error_kw={"ecolor": "#111111", "lw": 0.8, "capsize": 2.2}, zorder=2,
            )
            bar_patches.extend([(ax_c, p) for p in bres.patches])
            for xi, v, eh in zip(bx, vals, ehi):
                err_pts.append((ax_c, xi, v + eh, f"c_{sub_title[:6]}_{xi}"))
                ax_c.text(xi, v + eh + 10.0, f"{round(v):.0f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#111111")

        ax_c.set_xticks(xc)
        ax_c.set_xticklabels(["Starting from CN", "Starting from MCI"], fontsize=8.0)
        ax_c.set_xlim(-0.55, 1.55)
        ax_c.set_ylim(0, 540)
        ax_c.set_yticks([0, 100, 200, 300, 400, 500])
        if show_ylab:
            ax_c.set_ylabel("Expected months until\nfirst Alzheimer's diagnosis", fontsize=9.0, labelpad=3)
        else:
            plt.setp(ax_c.get_yticklabels(), visible=False)
            ax_c.tick_params(axis="y", length=2.5)
        ax_c.grid(False)
        ax_c.text(0.5, 1.03, sub_title, transform=ax_c.transAxes, ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#222222")

    # Shared legend above c1 & c2 in one row, outside the axes
    leg_c = [
        Patch(facecolor=COL_CN, edgecolor="#222222", lw=0.6, label="APOE e4 non-carriers"),
        Patch(facecolor=COL_AD, edgecolor="#222222", lw=0.6, hatch="///", label="APOE e4 carriers"),
    ]
    fig.legend(
        handles=leg_c, loc="lower center", bbox_to_anchor=(0.525, 0.458),
        ncol=2, frameon=False, fontsize=8.0, handlelength=1.5, columnspacing=1.5, handletextpad=0.4,
    )

    # Small note under panel c
    fig.text(
        0.525, 0.015,
        "Model-based estimates from the transition probabilities, not individual forecasts.",
        ha="center", va="bottom", fontsize=7.5, style="italic", color="#444444",
    )

    # Panel letters bold lowercase Arial top-left OUTSIDE axes
    fig.text(0.012, 0.955, "a", fontsize=10.5, fontweight="bold", ha="left", va="bottom", color="#000000")
    fig.text(0.468, 0.955, "b", fontsize=10.5, fontweight="bold", ha="left", va="bottom", color="#000000")
    fig.text(0.012, 0.460, "c", fontsize=10.5, fontweight="bold", ha="left", va="bottom", color="#000000")

    return fig, bar_patches, err_pts, node_circles, arrow_sample_pts, edge_label_tags


def main():
    setup_fonts()
    tmat = pd.read_csv(ENET_RESULTS / "n1_transition_matrices.csv")
    summ = pd.read_csv(ENET_RESULTS / "n1_summary_metrics.csv").set_index("stratum")

    ov = tmat[tmat["stratum"] == "Overall"]
    states = ["CN", "MCI", "AD"]
    P_emp = np.zeros((3, 3))
    P_12m = np.zeros((3, 3))
    for _, r in ov.iterrows():
        i, j = states.index(r["from_state"]), states.index(r["to_state"])
        P_emp[i, j] = float(r["row_prob"])
        P_12m[i, j] = float(r["p12m_prob"])

    print(f"[MCI->CN 12m-equivalent exact] {P_12m[1, 0]:.4f} (3-decimal: {P_12m[1, 0]:.3f})")

    cfg = {"node_fs": 6.6, "edge_fs": 7.3}
    fig, bps, eps, ncs, asps, eltags = build_figure(P_emp, P_12m, summ, cfg)
    issues = check_overlaps(fig, bps, eps, ncs, asps, eltags)
    if issues:
        plt.close(fig)
        raise AssertionError(f"Layout collision detected in Fig 13:\n" + "\n".join(issues[:12]))

    print("[LAYOUT OK] Zero text, node, arrow, bar, whisker, or clipping collisions across Fig 13.")
    pdf_path = OUT_DIR / "Fig13.pdf"
    png_path = OUT_DIR / "Fig13.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"[SAVED] {pdf_path} & {png_path} ({FIG_W_IN*25.4:.1f} x {FIG_H_IN*25.4:.1f} mm)")


if __name__ == "__main__":
    main()
