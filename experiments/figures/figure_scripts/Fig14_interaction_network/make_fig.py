"""
Fig. 14: Second-order feature-interaction network (31-feature T4 CatBoost stager).
a) Deterministic radial hub-and-spoke layout: top-5 hubs in central cluster, 26 remaining features on outer ring
   ordered by consensus Louvain community and degree; top 60 of 249 non-zero edges drawn (top 5 darker/thicker).
b) Full 31x31 log(1 + interaction strength) heatmap ordered by consensus community with community color strips,
   diagonal masked, dashed boundaries, slim equal-height colorbar, and external CSF Abeta42 zero-interaction callout.

Outputs: Fig14.pdf (vector, embedded TrueType fonts), Fig14.png (300 dpi), caption.tex, and copies Fig14.pdf to paper/figures/.
"""
from __future__ import annotations
import json
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _fig_style import ENET_RESULTS, ROOT_DIR, COL_CN, COL_TEAL, COL_AD

OUT_DIR = Path(__file__).resolve().parent
PAPER_FIG_DIR = ROOT_DIR / "paper" / "figures"

# Okabe-Ito community palette (Comm 2 cognitive core=blue, Comm 1 APOE/bio=green, Comm 3 ADAS/MRI=orange, Comm 0 isolated=grey)
COMM_COLORS = {
    2: COL_CN,     # #0072B2 Blue
    1: COL_TEAL,   # #009E73 Green
    3: COL_AD,     # #D55E00 Orange
    0: "#999999",  # Grey (isolated CSF Abeta42)
}
COMM_NAMES = {
    2: "Comm. 2 (Cog./CDR)",
    1: "Comm. 1 (APOE/Bio)",
    3: "Comm. 3 (Atrophy/Edu)",
    0: "Isolated (Abeta42)",
}

SHORT_LABELS = {
    "CDGLOBAL": "CDR Global", "MMSE": "MMSE", "CDRSB": "CDR-SB", "FAQTOTAL": "FAQ",
    "apoe4_count": "APOE e4", "TOTSCORE": "ADAS11", "entry_age": "Age",
    "whole_brain_norm": "WB/ICV", "Left.Amygdala_norm": "L.Amyg", "Right.Amygdala_norm": "R.Amyg",
    "hippo_combined_norm": "Hipp/ICV", "rh_middletemporal_thickness_combat": "R.MidT",
    "lh_middletemporal_thickness_combat": "L.MidT", "mri_gap_months": "MRI lag",
    "PTAU": "p-tau", "lh_entorhinal_thickness_combat": "L.Ent", "rh_entorhinal_thickness_combat": "R.Ent",
    "MOCA": "MoCA", "hippo_asymmetry": "HipAsym", "education_years": "Edu",
    "rh_precuneus_thickness_combat": "R.Prec", "lh_precuneus_thickness_combat": "L.Prec",
    "lateral_ventricle_combined_norm": "Vent/ICV", "ABETA_censored": "AB-cen", "TAU_censored": "Tau-cen",
    "sex": "Sex", "mri_obs": "MRI obs", "rh_fusiform_thickness_combat": "R.Fus",
    "lh_fusiform_thickness_combat": "L.Fus", "TAU": "t-tau", "ABETA": "CSF Abeta42",
}

HEATMAP_LABELS = {**SHORT_LABELS, "CDGLOBAL": "CDR-G", "apoe4_count": "APOE4", "ABETA": "Abeta42"}


def setup_fonts():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7.0,
        "axes.labelsize": 7.5,
        "xtick.labelsize": 6.0,
        "ytick.labelsize": 6.0,
        "legend.fontsize": 6.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2.0,
        "ytick.major.size": 2.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def node_size_pt2(deg: float, deg_max: float) -> float:
    """Scale weighted degree cleanly to [20, 400] pt^2."""
    if deg <= 0:
        return 20.0
    return 20.0 + 380.0 * (deg / deg_max)


def text_oriented_poly(t, renderer):
    """Exact 4-corner oriented polygon in display pixels for rotated or unrotated Text artists."""
    rot_deg = t.get_rotation() % 360.0
    if abs(rot_deg) < 1e-3 or abs(rot_deg - 90.0) < 1e-3 or abs(rot_deg - 180.0) < 1e-3 or abs(rot_deg - 270.0) < 1e-3:
        bb = t.get_window_extent(renderer=renderer)
        return np.array([[bb.x0, bb.y0], [bb.x1, bb.y0], [bb.x1, bb.y1], [bb.x0, bb.y1]])

    # Measure unrotated bounding box at the same position, then rotate around the anchor point
    orig_rot = t.get_rotation()
    t.set_rotation(0.0)
    bb0 = t.get_window_extent(renderer=renderer)
    t.set_rotation(orig_rot)

    ax = t.axes if t.axes is not None else t.figure
    anchor_px = t.get_transform().transform(t.get_position())
    th = np.deg2rad(orig_rot)
    c, s = np.cos(th), np.sin(th)
    R = np.array([[c, -s], [s, c]])
    corners0 = np.array([[bb0.x0, bb0.y0], [bb0.x1, bb0.y0], [bb0.x1, bb0.y1], [bb0.x0, bb0.y1]])
    return (corners0 - anchor_px) @ R.T + anchor_px


def sat_polys_intersect(p1: np.ndarray, p2: np.ndarray, shrink_px: float = 0.5) -> bool:
    """Separating Axis Theorem intersection check between two convex polygons."""
    # Shrink slightly toward centroid to avoid edge rounding false-positives
    c1 = p1.mean(axis=0)
    c2 = p2.mean(axis=0)
    def shrink(p, c):
        v = p - c
        n = np.linalg.norm(v, axis=1, keepdims=True)
        n = np.maximum(n, 1e-6)
        return p - np.minimum(shrink_px, 0.25 * n) * (v / n)
    q1 = shrink(p1, c1)
    q2 = shrink(p2, c2)

    for poly in (q1, q2):
        for i in range(4):
            edge = poly[(i + 1) % 4] - poly[i]
            axis = np.array([-edge[1], edge[0]])
            norm = np.hypot(axis[0], axis[1])
            if norm < 1e-9:
                continue
            axis /= norm
            proj1 = q1 @ axis
            proj2 = q2 @ axis
            if proj1.max() <= proj2.min() or proj2.max() <= proj1.min():
                return False
    return True


def check_overlaps(fig, node_centers_r_px, ax_a):
    """Verify all Text boxes stay inside figure bounds, don't intersect each other, and don't touch Panel a nodes."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_bb = fig.get_window_extent(renderer=renderer)

    seen = set()
    entries = []

    def add_t(t, ax_ref=None, kind="text"):
        if id(t) in seen:
            return
        s = t.get_text().strip()
        if not s:
            return
        seen.add(id(t))
        poly = text_oriented_poly(t, renderer)
        aabb = Bbox([[poly[:, 0].min(), poly[:, 1].min()], [poly[:, 0].max(), poly[:, 1].max()]])
        entries.append((kind, s.replace("\n", " "), t, ax_ref or t.axes, poly, aabb))

    for t in fig.texts:
        if t.get_visible():
            add_t(t, None, "fig")
    for ax in fig.axes:
        if not ax.axison:
            for t in ax.texts:
                if t.get_visible():
                    add_t(t, ax, "ax_a_txt")
            continue
        for t in list(ax.texts) + list(ax.get_xticklabels()) + list(ax.get_yticklabels()) + [ax.xaxis.label, ax.yaxis.label]:
            if t.get_visible():
                kind = "tick" if (t in ax.get_xticklabels() or t in ax.get_yticklabels()) else "ax_txt"
                add_t(t, ax, kind)
    for leg in fig.legends:
        for t in leg.get_texts():
            add_t(t, None, "leg")

    issues = []
    for kind, s, _, _, poly, bb in entries:
        if bb.x0 < fig_bb.x0 + 0.5 or bb.x1 > fig_bb.x1 - 0.5 or bb.y0 < fig_bb.y0 + 0.5 or bb.y1 > fig_bb.y1 - 0.5:
            issues.append(f"CLIP({kind}: '{s}' {tuple(round(v, 1) for v in bb.bounds)} vs {tuple(round(v, 1) for v in fig_bb.bounds)})")

    for i in range(len(entries)):
        k1, s1, _, _, p1, b1 = entries[i]
        for j in range(i + 1, len(entries)):
            k2, s2, _, _, p2, b2 = entries[j]
            if b1.overlaps(b2) and sat_polys_intersect(p1, p2):
                issues.append(f"TEXT_OVERLAP('{s1}' vs '{s2}')")

    # Panel a labels vs Panel a node circles
    for kind, s, t, tax, poly, tbb in entries:
        if tax is ax_a and kind == "ax_a_txt" and not s.startswith("MMSE-"):
            for fn, cx_px, cy_px, r_px in node_centers_r_px:
                near_x = min(max(cx_px, tbb.x0), tbb.x1)
                near_y = min(max(cy_px, tbb.y0), tbb.y1)
                if (near_x - cx_px) ** 2 + (near_y - cy_px) ** 2 < (r_px + 1.0) ** 2:
                    # Also verify true polygon vs circle distance
                    if np.min(np.hypot(poly[:, 0] - cx_px, poly[:, 1] - cy_px)) < r_px + 1.0 or (tbb.contains(cx_px, cy_px)):
                        issues.append(f"NODE_TEXT_OVERLAP('{s}' vs node '{fn}')")

    return issues


def main():
    setup_fonts()
    M = pd.read_csv(ENET_RESULTS / "n2_interaction_matrix_31x31.csv", index_col=0)
    nodes = pd.read_csv(ENET_RESULTS / "n2_node_metrics.csv")
    edges = pd.read_csv(ENET_RESULTS / "n2_all_edges_ranked.csv")
    with open(ENET_RESULTS / "network_summary.json", "r", encoding="utf-8") as f:
        nsum = json.load(f)["n2_summary"]

    n_nonzero = int((edges["interaction_strength"] > 0).sum())
    n_drawn = 60
    q_val = float(nsum["louvain_100seeds_modularity_mean_sd"][0])
    ari_val = float(nsum["louvain_100seeds_pairwise_ari_mean_sd_min"][0])
    core5 = int(nsum["5seed_edges_in_all_5_of_5"])
    print(f"[N2 METRICS] nonzero_edges={n_nonzero}, drawn={n_drawn}, Q={q_val:.4f}, ARI={ari_val:.3f}, 5seed_core={core5}/10")
    assert n_nonzero == 249

    nodes_ord = nodes.sort_values(["consensus_louvain_comm", "weighted_degree"], ascending=[True, False]).reset_index(drop=True)
    order_feats = nodes_ord["feature"].tolist()
    comm_map = nodes_ord.set_index("feature")["consensus_louvain_comm"].to_dict()
    deg_map = nodes_ord.set_index("feature")["weighted_degree"].to_dict()
    deg_max = float(nodes_ord["weighted_degree"].max())

    # Top-5 weighted-degree hubs alternating big/medium on central ring so circles stay cleanly separated
    top5_raw = nodes.sort_values("weighted_degree", ascending=False)["feature"].head(5).tolist()
    hub_ring_order = [top5_raw[0], top5_raw[3], top5_raw[1], top5_raw[4], top5_raw[2]]
    hub_set = set(hub_ring_order)

    outer_groups = []
    for c_id in [2, 1, 3, 0]:
        g = [f for f in nodes_ord[nodes_ord["consensus_louvain_comm"] == c_id]["feature"].tolist() if f not in hub_set]
        if g:
            outer_groups.append((c_id, g))
    n_outer = sum(len(g) for _, g in outer_groups)
    assert n_outer == 26 and len(hub_set) == 5

    # Explicit non-overlapping layout (7.2 x 4.2 in, Panel a & b ~ 1 : 1.05 width ratio)
    fig = plt.figure(figsize=(7.2, 4.2), dpi=300)
    ax_a = fig.add_axes([0.015, 0.135, 0.440, 0.810])
    ax_b = fig.add_axes([0.525, 0.195, 0.375, 0.720])

    # Ring center shifted slightly up/right inside ax_a so bottom-left inset box never intersects outer ring or labels
    xc, yc = 0.08, 0.12
    hub_r = 0.25
    pos = {}

    gap_deg = 14.0
    avail_deg = 360.0 - gap_deg * len(outer_groups)
    step_deg = avail_deg / n_outer
    cur_deg = 62.0
    outer_angles_deg = {}
    for _, g_feats in outer_groups:
        for f in g_feats:
            ang_rad = np.deg2rad(cur_deg)
            pos[f] = (xc + 1.0 * np.cos(ang_rad), yc + 1.0 * np.sin(ang_rad))
            outer_angles_deg[f] = cur_deg % 360.0
            cur_deg += step_deg
        cur_deg += gap_deg

    for k, hf in enumerate(hub_ring_order):
        ang = np.deg2rad(90.0 + k * 72.0)
        pos[hf] = (xc + hub_r * np.cos(ang), yc + hub_r * np.sin(ang))

    # --- Panel a: Interaction Network ---
    ax_a.set_xlim(-1.62, 1.56)
    ax_a.set_ylim(-1.62, 1.50)
    ax_a.set_aspect("equal", adjustable="box")
    ax_a.axis("off")

    top60 = edges.head(n_drawn).copy()
    w_min = float(top60["interaction_strength"].min())
    w_max = float(top60["interaction_strength"].max())
    for idx_e in range(len(top60) - 1, -1, -1):
        r = top60.iloc[idx_e]
        u, v, w = r["feature_1"], r["feature_2"], float(r["interaction_strength"])
        is_top5 = idx_e < 5
        lw = 0.3 + 2.7 * ((w - w_min) / max(w_max - w_min, 1e-9))
        col = "#333333" if is_top5 else "#9a9a9a"
        alp = 0.85 if is_top5 else 0.50
        arr = patches.FancyArrowPatch(
            pos[u], pos[v],
            connectionstyle="arc3,rad=0.08",
            arrowstyle="-", lw=lw, color=col, alpha=alp,
            zorder=2 if is_top5 else 1,
        )
        ax_a.add_patch(arr)

    for f in order_feats:
        x, y = pos[f]
        sz = node_size_pt2(deg_map[f], deg_max)
        ax_a.scatter(
            x, y, s=sz, color=COMM_COLORS[comm_map[f]],
            edgecolors="#333333", linewidths=0.6, zorder=3,
        )

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    dpi = fig.dpi
    px_per_data = ax_a.transData.transform((1.0, 0.0))[0] - ax_a.transData.transform((0.0, 0.0))[0]

    node_centers_r_px = []
    node_r_data_map = {}
    for f in order_feats:
        dc = ax_a.transData.transform(pos[f])
        sz = node_size_pt2(deg_map[f], deg_max)
        r_px = np.sqrt(sz / np.pi) * (dpi / 72.0)
        node_centers_r_px.append((f, dc[0], dc[1], r_px))
        node_r_data_map[f] = r_px / px_per_data

    # Assert central hub circles do not touch
    hub_info = [x for x in node_centers_r_px if x[0] in hub_set]
    for i in range(len(hub_info)):
        for j in range(i + 1, len(hub_info)):
            f1, x1p, y1p, r1p = hub_info[i]
            f2, x2p, y2p, r2p = hub_info[j]
            d_px = np.hypot(x2p - x1p, y2p - y1p)
            assert d_px > (r1p + r2p + 0.5), f"Hub nodes touch: {f1} & {f2}"

    # Hub labels placed cleanly outside each hub circle facing away from (xc, yc)
    hub_lbl_objs = []
    for f in hub_ring_order:
        x, y = pos[f]
        ang = np.arctan2(y - yc, x - xc)
        r_d = node_r_data_map[f]
        lx = x + (r_d + 0.045) * np.cos(ang)
        ly = y + (r_d + 0.045) * np.sin(ang)
        ha = "left" if np.cos(ang) >= -0.15 else "right"
        va = "bottom" if np.sin(ang) >= 0.0 else "top"
        t_h = ax_a.text(
            lx, ly, SHORT_LABELS[f], fontsize=6.5, fontweight="bold",
            ha=ha, va=va, color="#111111",
            bbox={"boxstyle": "round,pad=0.07", "fc": "white", "ec": "none", "alpha": 0.8},
            zorder=5,
        )
        hub_lbl_objs.append((f, ang, lx, ly, t_h))

    # Tangential overlap nudge among hub labels if needed
    fig.canvas.draw()
    for i in range(len(hub_lbl_objs)):
        _, _, _, _, t1 = hub_lbl_objs[i]
        b1 = t1.get_window_extent(renderer=renderer)
        for j in range(i + 1, len(hub_lbl_objs)):
            f2, ang2, lx2, ly2, t2 = hub_lbl_objs[j]
            b2 = t2.get_window_extent(renderer=renderer)
            if b1.overlaps(b2):
                t2.set_position((lx2 - 0.10 * np.sin(ang2), ly2 + 0.10 * np.cos(ang2)))

    # Outer-ring labels strictly outside node radius (r_node_max ~ 0.07 -> 1.115 clears every outer circle)
    for f, deg_ang in outer_angles_deg.items():
        rad_a = np.deg2rad(deg_ang)
        r_lbl = 1.0 + max(0.095, node_r_data_map[f] + 0.050)
        lx, ly = xc + r_lbl * np.cos(rad_a), yc + r_lbl * np.sin(rad_a)
        on_left = 90.0 < deg_ang < 270.0
        rot = deg_ang - 180.0 if on_left else deg_ang
        ha = "right" if on_left else "left"
        ax_a.text(
            lx, ly, SHORT_LABELS[f], fontsize=6.5, color="#111111",
            ha=ha, va="center", rotation=rot, rotation_mode="anchor", zorder=5,
        )

    # Bottom-left inset box strictly outside the shifted ring, reading top 5 edges from data
    top5_lines = []
    for k in range(5):
        r = edges.iloc[k]
        top5_lines.append(f"{SHORT_LABELS[r['feature_1']]}-{SHORT_LABELS[r['feature_2']]} {r['interaction_strength']:.2f}")
    ax_a.text(
        0.00, 0.00, "\n".join(top5_lines), transform=ax_a.transAxes,
        fontsize=6.5, va="bottom", ha="left", color="#222222", linespacing=1.18,
        bbox={"boxstyle": "round,pad=0.22", "fc": "#FAFAFA", "ec": "#CCCCCC", "lw": 0.6},
        zorder=6,
    )

    # --- Panel b: 31 x 31 Heatmap ---
    M_ord = np.log1p(M.loc[order_feats, order_feats].values)
    diag_mask = np.eye(len(order_feats), dtype=bool)
    M_masked = np.ma.masked_where(diag_mask, M_ord)
    cmap_hm = plt.cm.YlOrRd.copy()
    cmap_hm.set_bad(color="#D8D8D8")

    im = ax_b.imshow(M_masked, cmap=cmap_hm, vmin=0.0, interpolation="nearest")
    ax_b.set_xticks(np.arange(-0.5, 31, 1), minor=True)
    ax_b.set_yticks(np.arange(-0.5, 31, 1), minor=True)
    ax_b.grid(which="minor", color="white", linestyle="-", linewidth=0.2)
    ax_b.tick_params(which="minor", length=0)

    comms_arr = nodes_ord["consensus_louvain_comm"].values
    for idx_f, cid in enumerate(comms_arr):
        col_c = COMM_COLORS[int(cid)]
        ax_b.add_patch(patches.Rectangle((-1.18, idx_f - 0.5), 0.60, 1.0, facecolor=col_c, edgecolor="none", zorder=4))
        ax_b.add_patch(patches.Rectangle((idx_f - 0.5, -1.18), 1.0, 0.60, facecolor=col_c, edgecolor="none", zorder=4))

    for idx_b in range(1, len(comms_arr)):
        if comms_arr[idx_b] != comms_arr[idx_b - 1]:
            ax_b.axhline(idx_b - 0.5, color="#444444", lw=0.8, ls="--", zorder=5)
            ax_b.axvline(idx_b - 0.5, color="#444444", lw=0.8, ls="--", zorder=5)

    hm_ticks = [HEATMAP_LABELS[f] for f in order_feats]
    ax_b.set_xticks(np.arange(len(order_feats)))
    ax_b.set_xticklabels(hm_ticks, rotation=90, fontsize=6.0, ha="center")
    ax_b.set_yticks(np.arange(len(order_feats)))
    ax_b.set_yticklabels(hm_ticks, fontsize=6.0, va="center")
    ax_b.set_xlim(-1.25, 30.5)
    ax_b.set_ylim(30.5, -1.25)
    ax_b.set_aspect("equal", adjustable="box")

    # External callout for CSF Abeta42 zero-interaction column cleanly above top-left community strip
    abeta_idx = order_feats.index("ABETA")
    ax_b.annotate(
        "CSF Abeta42: no interactions", xy=(abeta_idx, -1.20), xytext=(abeta_idx + 1.5, -2.5),
        xycoords="data", textcoords="data", fontsize=6.2, color="#444444", va="bottom", ha="left",
        arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.5}, annotation_clip=False,
    )

    # Slim equal-height colorbar (0.15 in wide) on the right
    fig.canvas.draw()
    bb_b = ax_b.get_position()
    cbar_w_frac = 0.15 / 7.2
    cax_b = fig.add_axes([bb_b.x1 + 0.014, bb_b.y0, cbar_w_frac, bb_b.height])
    cb = fig.colorbar(im, cax=cax_b)
    cb.set_label("log(1 + interaction strength)", fontsize=7.0, labelpad=3)
    cb.ax.tick_params(labelsize=6.0, width=0.5, length=2.0)

    # Single-line stats below Panel a axes (outside plot area) & full-width compact bottom legend
    bb_a = ax_a.get_position()
    fig.text(
        0.015, 0.072,
        f"Louvain Q = {q_val:.4f} (weak modularity) | 100-seed ARI = {ari_val:.3f} | 5-seed top-10 core: {core5}/10",
        ha="left", va="bottom", fontsize=6.5, color="#222222",
    )

    leg_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COMM_COLORS[2], markeredgecolor="#333333", markersize=5.0, label=COMM_NAMES[2]),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COMM_COLORS[1], markeredgecolor="#333333", markersize=5.0, label=COMM_NAMES[1]),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COMM_COLORS[3], markeredgecolor="#333333", markersize=5.0, label=COMM_NAMES[3]),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COMM_COLORS[0], markeredgecolor="#333333", markersize=4.0, label=COMM_NAMES[0]),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#DDDDDD", markeredgecolor="#333333", markersize=4.0, label="Deg. 5"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#DDDDDD", markeredgecolor="#333333", markersize=8.5, label="Deg. 40"),
    ]
    fig.legend(
        handles=leg_handles, loc="lower center", bbox_to_anchor=(0.50, 0.006),
        ncol=6, frameon=False, fontsize=6.2, handletextpad=0.3, columnspacing=0.7,
    )

    # Bold 10 pt panel letters top-left OUTSIDE axes
    fig.text(0.010, 0.945, "a", fontsize=10.0, fontweight="bold", ha="left", va="bottom", color="#000000")
    fig.text(bb_b.x0 - 0.055, 0.945, "b", fontsize=10.0, fontweight="bold", ha="left", va="bottom", color="#000000")

    issues = check_overlaps(fig, node_centers_r_px, ax_a)
    if issues:
        print("[COLLISION DIAGNOSTIC]\n" + "\n".join(issues[:25]))
        raise AssertionError(f"Layout collision check found {len(issues)} issues")

    print("[LAYOUT OK] Zero text overlaps, zero node overlaps, zero clipping across Fig 14.")
    pdf_path = OUT_DIR / "Fig14.pdf"
    png_path = OUT_DIR / "Fig14.png"
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=300)
    plt.close(fig)

    cap = (
        r"\textbf{Fig. 14} Second-order feature-interaction network from the 31-feature tier-specific T4 CatBoost stager: "
        r"\textbf{a} hub-and-spoke layout of the interaction backbone where the five highest weighted-degree features form the central cluster, "
        r"the remaining 26 features sit on the outer ring grouped by 100-seed Louvain consensus community, node area is proportional to weighted degree, "
        r"and the 60 strongest of 249 non-zero interactions are drawn (edge width proportional to strength; top five darker); "
        r"modularity $Q = 0.0496$ indicates hub-centric rather than modular partitioning; "
        r"\textbf{b} full $31 \times 31$ interaction heatmap ordered by consensus community (dashed boundaries); CSF A$\beta_{42}$ has zero interactions"
    )
    (OUT_DIR / "caption.tex").write_text(cap + "\n", encoding="utf-8")

    PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(pdf_path, PAPER_FIG_DIR / "Fig14.pdf")
    print(f"[SAVED] {pdf_path}, {png_path}, caption.tex, and copied {PAPER_FIG_DIR / 'Fig14.pdf'}")


if __name__ == "__main__":
    main()
