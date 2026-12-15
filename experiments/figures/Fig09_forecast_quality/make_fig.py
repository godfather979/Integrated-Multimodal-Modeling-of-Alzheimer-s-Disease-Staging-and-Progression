"""
Fig. 9: Forecast error structure and stage-conditional Mondrian conformal intervals (E00f test, N=1,135).
a) Predicted vs observed 12-month MMSE change (2D density histogram + y=x + 2-pt binned means with 95% CIs)
b) Absolute 12-month MMSE error boxplots by stage vs validation-fitted 90% Mondrian half-widths
c) Empirical 90% interval coverage across MMSE, CDR-Global, and ADAS-Cog 11 at 6, 12, and 24 months
d) 12-month MMSE MAE by stage: Model B vs Persistence (no change) with 95% patient-cluster bootstrap CIs

Outputs ONLY: Fig9.pdf (vector, embedded TrueType fonts) and Fig9.png (300 dpi) alongside make_fig.py.
"""
from __future__ import annotations
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _fig_style import (
    load_e00f_ssot, assert_close_ssot, E00F_PARQUET, E00F_RESULTS, PRIVATE_DIR,
    COL_CN, COL_MCI, COL_AD, COL_TEAL,
)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from common.loaders import get_time_axis_df, import_twin_constants, load_and_verify_splits, load_config
from common.metrics import cluster_bootstrap_ci
from 01_cohort_freeze.run import build_anchors_with_history
from 06_paper_tables_and_audit.run_all import build_final_feature_tiers

OUT_DIR = Path(__file__).resolve().parent
MM_TO_IN = 1.0 / 25.4
FIG_W_IN = 174.0 * MM_TO_IN
FIG_H_IN = 132.0 * MM_TO_IN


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


def load_all_data():
    ssot = load_e00f_ssot()
    cov_df = pd.read_csv(E00F_RESULTS / "model_b_coverage_final.csv")
    sub_df = pd.read_csv(E00F_RESULTS / "model_b_subgroups_history_final.csv")

    for r in ssot["model_b_coverage_test"]:
        c_row = cov_df[(cov_df["target"] == r["target"]) & (cov_df["horizon_m"] == r["horizon_m"])].iloc[0]
        assert_close_ssot(f"Fig9_cov_{r['target']}_{r['horizon_m']}", c_row["coverage_pct"], r["coverage_pct"], 0.02)

    cfg = load_config()
    orig_tiers, _, _, _ = import_twin_constants(cfg)
    final_tiers = build_final_feature_tiers(orig_tiers)
    t2b_cols = [c if c != "MMSCORE" else "MMSE" for c in final_tiers["T2b"]]
    feat_cols = [f"feat_{c}" for c in t2b_cols]
    splits, _ = load_and_verify_splits(cfg)

    df_raw = pd.read_parquet(E00F_PARQUET)
    if "MMSCORE" in df_raw.columns:
        df_raw["MMSE"] = df_raw["MMSCORE"].fillna(df_raw["MMSE"])
        df_raw = df_raw.drop(columns=["MMSCORE"])
    df_time = get_time_axis_df(df_raw)
    df_va = df_time[df_time["subject_id"].isin(splits["val"])].copy()
    df_te = df_time[df_time["subject_id"].isin(splits["test"])].copy()

    anc_va12 = build_anchors_with_history(df_va, 12, t2b_cols, cfg["horizon_tolerance_months"]).dropna(subset=["future_MMSE", "anchor_MMSE"])
    anc_te12 = build_anchors_with_history(df_te, 12, t2b_cols, cfg["horizon_tolerance_months"]).dropna(subset=["future_MMSE", "anchor_MMSE"])
    assert len(anc_te12) == 1135 and anc_te12["subject_id"].nunique() == 266

    reg = CatBoostRegressor()
    reg.load_model(str(PRIVATE_DIR / "e00f_weights/progression_gbm_MMSE_12m_e00f.cbm"))

    # Recompute validation-fitted Mondrian 90% half-widths
    va_res = np.abs(anc_va12["future_MMSE"].values - reg.predict(anc_va12[feat_cols].astype(float)))
    q_map = {}
    for dx in [1, 2, 3]:
        rd = va_res[anc_va12["anchor_dx"].values == dx]
        q_lvl = min(1.0, 0.90 * (len(rd) + 1) / len(rd))
        q_map[dx] = float(np.quantile(rd, q_lvl))

    # Test residuals & deltas
    pred_te = reg.predict(anc_te12[feat_cols].astype(float))
    obs_delta = anc_te12["future_MMSE"].values - anc_te12["anchor_MMSE"].values
    pred_delta = pred_te - anc_te12["anchor_MMSE"].values
    abs_err_model = np.abs(anc_te12["future_MMSE"].values - pred_te)
    abs_err_pers = np.abs(anc_te12["future_MMSE"].values - anc_te12["anchor_MMSE"].values)
    dx_te = anc_te12["anchor_dx"].values
    sid_te = anc_te12["subject_id"].values

    # Panel a: 2-point binned means of predicted change with 95% patient-cluster bootstrap CIs
    bin_edges = np.arange(-12.5, 8.0, 2.0)  # steps of 2: [-12.5,-10.5), [-10.5,-8.5), ..., [5.5,7.5)
    bin_stats = []
    dropped_bins = []
    for b0, b1 in zip(bin_edges[:-1], bin_edges[1:]):
        m = (obs_delta >= b0) & (obs_delta < b1)
        cnt = int(m.sum())
        if cnt == 0:
            continue
        if cnt < 20:
            dropped_bins.append((f"[{b0:.1f},{b1:.1f})", cnt))
            continue
        pt, lo, hi = cluster_bootstrap_ci(sid_te[m], lambda idx, y=pred_delta[m]: float(np.mean(y[idx])), n_boot=1000, seed=42)
        bx = float(np.mean(obs_delta[m]))
        bin_stats.append((bx, pt, lo, hi, cnt))
    print(f"[BIN COUNTS >= 20] {[(round(x[0],2), x[4]) for x in bin_stats]}")
    print(f"[DROPPED BINS < 20] {dropped_bins}")
    # Check if tail bins shrink toward 0 relative to y=x
    tail_shrink = any(abs(pt) < abs(bx) - 0.5 for bx, pt, _, _, _ in bin_stats if abs(bx) >= 3.0)

    # Panel d: Model B and Persistence MAE + 95% cluster CIs by stage
    st_sub = sub_df[(sub_df["horizon_m"] == 12) & (sub_df["stratum"].isin(["Stage_CN", "Stage_MCI", "Stage_AD"]))].set_index("stratum")
    stage_mae = []
    for dx, st_key, lbl in [(1, "Stage_CN", "CN"), (2, "Stage_MCI", "MCI"), (3, "Stage_AD", "AD")]:
        m = dx_te == dx
        pm, lm, hm = cluster_bootstrap_ci(sid_te[m], lambda idx, y=abs_err_model[m]: float(np.mean(y[idx])), n_boot=1000, seed=42)
        pp, lp, hp = cluster_bootstrap_ci(sid_te[m], lambda idx, y=abs_err_pers[m]: float(np.mean(y[idx])), n_boot=1000, seed=42)
        assert_close_ssot(f"Fig9_d_{lbl}_mae", pm, float(st_sub.loc[st_key, "model_mae"]), 1e-3)
        assert_close_ssot(f"Fig9_d_{lbl}_pers", pp, float(st_sub.loc[st_key, "persistence_mae"]), 1e-3)
        stage_mae.append((lbl, int(m.sum()), pm, lm, hm, pp, lp, hp))

    return {
        "q_map": q_map,
        "obs_delta": obs_delta,
        "pred_delta": pred_delta,
        "bin_stats": bin_stats,
        "tail_shrink": tail_shrink,
        "abs_err": abs_err_model,
        "dx_te": dx_te,
        "cov_df": cov_df,
        "stage_mae": stage_mae,
    }


def check_collisions(fig, box_obs, line_segs, markers, bars):
    """Programmatic bounding-box check: text vs text, bars, markers, lines, box whiskers, figure edges."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_bb = fig.get_window_extent(renderer=renderer)

    seen = set()
    texts = []

    def add_t(t, force_ax=None):
        if id(t) in seen:
            return
        s = t.get_text().strip()
        if not s:
            return
        seen.add(id(t))
        texts.append((s.replace("\n", " "), t, force_ax or t.axes, t.get_window_extent(renderer=renderer)))

    for t in fig.texts:
        add_t(t)
    for ax in fig.axes:
        for t in list(ax.texts) + list(ax.get_xticklabels()) + list(ax.get_yticklabels()) + [ax.xaxis.label, ax.yaxis.label]:
            add_t(t, ax)
        leg = ax.get_legend()
        if leg is not None:
            for t in leg.get_texts():
                add_t(t, None)
    for leg in fig.legends:
        for t in leg.get_texts():
            add_t(t, None)

    issues = []
    for s, _, _, bb in texts:
        if bb.x0 < fig_bb.x0 + 0.5 or bb.x1 > fig_bb.x1 - 0.5 or bb.y0 < fig_bb.y0 + 0.5 or bb.y1 > fig_bb.y1 - 0.5:
            issues.append(f"CLIP('{s}': {tuple(round(v, 1) for v in bb.bounds)} vs {tuple(round(v, 1) for v in fig_bb.bounds)})")

    for i in range(len(texts)):
        s1, _, _, b1 = texts[i]
        b1s = b1.shrunk(0.98, 0.96)
        for j in range(i + 1, len(texts)):
            s2, _, _, b2 = texts[j]
            b2s = b2.shrunk(0.98, 0.96)
            if b1s.overlaps(b2s):
                issues.append(f"TEXT_OVERLAP('{s1}' vs '{s2}')")

    # Bars
    for ax, rect in bars:
        rbb = rect.get_window_extent(renderer=renderer)
        for s, _, tax, tbb in texts:
            if tax is ax and tbb.shrunk(0.98, 0.96).overlaps(rbb):
                issues.append(f"BAR_OVERLAP('{s}')")

    # Markers / errorbar caps
    for ax, px, py, tag in markers:
        dp = ax.transData.transform((px, py))
        mbb = Bbox([[dp[0] - 4.0, dp[1] - 4.0], [dp[0] + 4.0, dp[1] + 4.0]])
        for s, _, tax, tbb in texts:
            if tax is ax and tbb.shrunk(0.98, 0.96).overlaps(mbb):
                issues.append(f"MARKER_OVERLAP('{s}' vs {tag})")

    # Line segments (e.g. half-width segments, 90% nominal line, diagonal)
    for ax, x0, y0, x1, y1, tag in line_segs:
        p0 = ax.transData.transform((x0, y0))
        p1 = ax.transData.transform((x1, y1))
        lbb = Bbox([[min(p0[0], p1[0]) - 1.5, min(p0[1], p1[1]) - 1.5], [max(p0[0], p1[0]) + 1.5, max(p0[1], p1[1]) + 1.5]])
        for s, _, tax, tbb in texts:
            if tax is ax and tbb.shrunk(0.98, 0.96).overlaps(lbb):
                issues.append(f"LINE_OVERLAP('{s}' vs {tag})")

    # Boxplot boxes, whiskers, caps
    for ax, artist_list, tag in box_obs:
        for art in artist_list:
            abb = art.get_window_extent(renderer=renderer)
            for s, _, tax, tbb in texts:
                if tax is ax and tbb.shrunk(0.98, 0.96).overlaps(abb):
                    issues.append(f"BOX_OVERLAP('{s}' vs {tag})")

    return issues


def build_figure(d, include_cov_labels: bool, cfg: dict):
    fig = plt.figure(figsize=(FIG_W_IN, FIG_H_IN), dpi=300)

    # Explicit non-overlapping 2x2 axes rectangles
    col1_x, col2_x = 0.115, 0.600
    w_a, w_std = 0.320, 0.365
    row1_y, row2_y = 0.575, 0.085
    h_row = 0.325

    ax_a = fig.add_axes([col1_x, row1_y, w_a, h_row])
    ax_b = fig.add_axes([col2_x, row1_y, w_std, h_row])
    ax_c = fig.add_axes([col1_x, row2_y, w_std, h_row])
    ax_d = fig.add_axes([col2_x, row2_y, w_std, h_row])

    bars, markers, line_segs, box_obs = [], [], [], []

    # --- Panel a: 2D density histogram (LogNorm, visible low-end blue) + y=x + binned means (>=20 anchors) ---
    obs_d, pred_d = d["obs_delta"], d["pred_delta"]
    x_edges = np.arange(-12.5, 8.5, 1.0)
    y_edges = np.arange(-12.5, 8.5, 0.5)
    cmap_vis = LinearSegmentedColormap.from_list(
        "BluesVis", plt.cm.Blues(np.linspace(0.24, 0.96, 256))
    )
    h2 = ax_a.hist2d(
        obs_d, pred_d, bins=[x_edges, y_edges], cmap=cmap_vis,
        norm=LogNorm(vmin=1, vmax=max(100, int(np.histogram2d(obs_d, pred_d, bins=[x_edges, y_edges])[0].max()))),
        cmin=1, zorder=1,
    )
    ax_a.set_xlim(-12.5, 7.5)
    ax_a.set_ylim(-12.5, 7.5)
    ax_a.set_aspect("equal", adjustable="box")
    fig.canvas.draw()
    ab = ax_a.get_position()
    cax = fig.add_axes([ab.x1 + 0.010, ab.y0 + 0.015, 0.014, ab.height - 0.030])
    cbar = fig.colorbar(h2[3], cax=cax)
    cbar.set_ticks([1, 3, 10, 30, 100])
    cbar.set_ticklabels(["1", "3", "10", "30", "100"])
    cbar.ax.minorticks_off()
    cbar.ax.tick_params(labelsize=7.0, width=0.5, length=2.0)
    cbar.set_label("Anchors", fontsize=8.0, labelpad=3)

    ax_a.axhline(0.0, color="#CCCCCC", lw=0.7, zorder=2)
    ax_a.axvline(0.0, color="#CCCCCC", lw=0.7, zorder=2)
    ax_a.plot([-12.5, 7.5], [-12.5, 7.5], "--", color="#222222", lw=0.9, zorder=3, label="y = x")

    for bx, pt, lo, hi, cnt in d["bin_stats"]:
        ax_a.errorbar(
            bx, pt, yerr=[[pt - lo], [hi - pt]],
            fmt="o", color="#111111", ecolor="#111111", ms=3.5, elinewidth=0.9, capsize=2.0, zorder=4,
        )
        markers.append((ax_a, bx, pt, f"a_bin_{bx:.1f}"))
        markers.append((ax_a, bx, hi, f"a_bin_hi_{bx:.1f}"))
        markers.append((ax_a, bx, lo, f"a_bin_lo_{bx:.1f}"))

    if d["tail_shrink"]:
        ax_a.text(-11.8, 6.2, "Predictions shrink\ntoward zero", va="top", ha="left", fontsize=7.5, color="#333333")
    ax_a.set_xticks([-10, -5, 0, 5])
    ax_a.set_yticks([-10, -5, 0, 5])
    ax_a.set_xlabel("Observed 12-month\nMMSE change (points)", fontsize=9.0, labelpad=3)
    ax_a.set_ylabel("Predicted 12-month\nMMSE change (points)", fontsize=9.0, labelpad=3)
    ax_a.grid(False)

    leg_a = [
        Line2D([0], [0], color="#222222", ls="--", lw=0.9, label="y = x"),
        Line2D([0], [0], color="#111111", marker="o", ls="none", ms=3.8, label="2-pt bin mean (95% CI)"),
    ]
    ax_a.legend(handles=leg_a, loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=2, frameon=False, fontsize=7.6, handlelength=1.4, columnspacing=0.8, handletextpad=0.3)

    # --- Panel b: Absolute error boxplots vs validation-fitted 90% half-widths ---
    res_groups = [d["abs_err"][d["dx_te"] == code] for code in [1, 2, 3]]
    bp = ax_b.boxplot(
        res_groups, positions=[1, 2, 3], widths=0.44, patch_artist=True, showfliers=False,
        medianprops={"color": "#111111", "lw": 1.1},
        whiskerprops={"color": "#222222", "lw": 0.8},
        capprops={"color": "#222222", "lw": 0.8},
    )
    for patch, col, ht in zip(bp["boxes"], [COL_CN, COL_MCI, COL_AD], ["", "///", "xx"]):
        patch.set_facecolor(col)
        patch.set_edgecolor("#222222")
        patch.set_linewidth(0.7)
        if ht:
            patch.set_hatch(ht)
    box_obs.append((ax_b, bp["boxes"] + bp["whiskers"] + bp["caps"], "b_boxplot"))

    q_map = d["q_map"]
    for pos, dx in zip([1, 2, 3], [1, 2, 3]):
        q = q_map[dx]
        x_seg_lo, x_seg_hi = pos - 0.27, pos + 0.36
        ax_b.plot([x_seg_lo, x_seg_hi], [q, q], "-", color="#000000", lw=1.6, zorder=5)
        line_segs.append((ax_b, x_seg_lo, q, x_seg_hi, q, f"b_hw_{dx}"))
        # Place numeric value cleanly to the right of the vertical whisker/cap, above the segment
        ax_b.text(pos + 0.145, q + 0.16, f"+/-{q:.2f}", ha="left", va="bottom", fontsize=8.0, fontweight="bold", color="#111111", zorder=6)

    ax_b.set_xticks([1, 2, 3])
    ax_b.set_xticklabels([
        f"CN\n(n={int((d['dx_te']==1).sum())})",
        f"MCI\n(n={int((d['dx_te']==2).sum())})",
        f"AD\n(n={int((d['dx_te']==3).sum())})",
    ], fontsize=8.0)
    ax_b.set_xlim(0.45, 3.62)
    ax_b.set_ylim(0, 8.2)
    ax_b.set_yticks([0, 2, 4, 6, 8])
    ax_b.set_ylabel("Absolute error (MMSE points)", fontsize=9.0, labelpad=3)
    ax_b.grid(False)
    leg_b = [Line2D([0], [0], color="#000000", lw=1.6, label="90% interval half-width (validation)")]
    ax_b.legend(handles=leg_b, loc="lower center", bbox_to_anchor=(0.50, 1.01), frameon=False, fontsize=8.0)

    # --- Panel c: Empirical coverage of 90% intervals ---
    cov_df = d["cov_df"]
    horizons = [6, 12, 24]
    xc = np.arange(3, dtype=float)
    w_c = 0.24
    ax_c.axhline(90.0, color="#333333", ls="--", lw=0.9, zorder=1)
    line_segs.append((ax_c, -0.5, 90.0, 2.5, 90.0, "c_nom90"))

    cov_specs = [
        ("MMSE", "MMSE", COL_CN, ""),
        ("CDGLOBAL", "CDR-Global", COL_MCI, "///"),
        ("TOTSCORE", "ADAS-Cog 11", COL_TEAL, "xx"),
    ]
    for ti, (tgt, lbl, col, ht) in enumerate(cov_specs):
        sub_c = cov_df[cov_df["target"] == tgt].set_index("horizon_m").loc[horizons]
        vals = sub_c["coverage_pct"].values
        yerr_lo = vals - sub_c["ci_lo_pct"].values
        yerr_hi = sub_c["ci_hi_pct"].values - vals
        bx = xc + (ti - 1) * w_c
        b_res = ax_c.bar(
            bx, vals - 80.0, bottom=80.0, width=w_c, color=col, edgecolor="#222222", lw=0.6, hatch=ht, zorder=2,
        )
        ax_c.errorbar(
            bx, vals, yerr=[yerr_lo, yerr_hi], fmt="none", ecolor="#111111", elinewidth=0.75, capsize=2.0, zorder=3,
        )
        bars.extend([(ax_c, p) for p in b_res.patches])
        for xi, v, yh in zip(bx, vals, yerr_hi):
            markers.append((ax_c, xi, v + yh, f"c_err_{tgt}_{xi:.1f}"))
            if include_cov_labels:
                ax_c.text(xi, v + yh + 0.45, f"{v:.1f}", ha="center", va="bottom", fontsize=cfg["cov_fs"], color="#111111")

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(["6 mo", "12 mo", "24 mo"], fontsize=8.0)
    ax_c.set_xlim(-0.5, 2.5)
    ax_c.set_ylim(80, 100)
    ax_c.set_yticks([80, 85, 90, 95, 100])
    ax_c.set_xlabel("Forecast horizon", fontsize=9.0, labelpad=3)
    ax_c.set_ylabel("Empirical coverage (%; axis starts at 80%)", fontsize=8.5, labelpad=2)
    ax_c.grid(False)

    leg_c = [
        Patch(facecolor=COL_CN, edgecolor="#222222", lw=0.6, label="MMSE"),
        Patch(facecolor=COL_MCI, edgecolor="#222222", lw=0.6, hatch="///", label="CDR-Global"),
        Patch(facecolor=COL_TEAL, edgecolor="#222222", lw=0.6, hatch="xx", label="ADAS-Cog 11"),
        Line2D([0], [0], color="#333333", ls="--", lw=0.9, label="90%"),
    ]
    ax_c.legend(handles=leg_c, loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=4, frameon=False, fontsize=7.4, handlelength=1.2, columnspacing=0.6, handletextpad=0.3)

    # --- Panel d: 12-month MMSE MAE by baseline stage vs Persistence (no change) ---
    xd = np.arange(3, dtype=float)
    w_d = 0.34
    st_rows = d["stage_mae"]
    m_vals = [r[2] for r in st_rows]
    m_lo = [r[2] - r[3] for r in st_rows]
    m_hi = [r[4] - r[2] for r in st_rows]
    p_vals = [r[5] for r in st_rows]
    p_lo = [r[5] - r[6] for r in st_rows]
    p_hi = [r[7] - r[5] for r in st_rows]

    bm = ax_d.bar(
        xd - w_d / 2, m_vals, width=w_d, color=COL_CN, edgecolor="#222222", lw=0.6,
        yerr=[m_lo, m_hi], error_kw={"ecolor": "#111111", "lw": 0.8, "capsize": 2.2}, zorder=2,
    )
    bp_bar = ax_d.bar(
        xd + w_d / 2, p_vals, width=w_d, color=COL_MCI, edgecolor="#222222", lw=0.6, hatch="///",
        yerr=[p_lo, p_hi], error_kw={"ecolor": "#111111", "lw": 0.8, "capsize": 2.2}, zorder=2,
    )
    bars.extend([(ax_d, p) for p in bm.patches + bp_bar.patches])
    for xi, mv, mh, pv, ph in zip(xd, m_vals, m_hi, p_vals, p_hi):
        markers.append((ax_d, xi - w_d / 2, mv + mh, f"d_m_hi_{xi}"))
        markers.append((ax_d, xi + w_d / 2, pv + ph, f"d_p_hi_{xi}"))
        ax_d.text(xi - w_d / 2, mv + mh + 0.08, f"{mv:.2f}", ha="center", va="bottom", fontsize=7.6, color="#111111")
        ax_d.text(xi + w_d / 2, pv + ph + 0.08, f"{pv:.2f}", ha="center", va="bottom", fontsize=7.6, color="#111111")

    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([f"{r[0]}\n(n={r[1]})" for r in st_rows], fontsize=8.0)
    ax_d.set_xlim(-0.55, 2.55)
    ax_d.set_ylim(0, 3.25)
    ax_d.set_yticks([0.0, 1.0, 2.0, 3.0])
    ax_d.set_ylabel("12-month MMSE MAE (points)", fontsize=9.0, labelpad=3)
    ax_d.grid(False)

    leg_d = [
        Patch(facecolor=COL_CN, edgecolor="#222222", lw=0.6, label="Model B"),
        Patch(facecolor=COL_MCI, edgecolor="#222222", lw=0.6, hatch="///", label="Persistence (no change)"),
    ]
    ax_d.legend(handles=leg_d, loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=2, frameon=False, fontsize=8.0, handlelength=1.4, columnspacing=1.0, handletextpad=0.35)

    # Panel letters bold lowercase Arial top-left OUTSIDE each axes
    for ax, let, lx in [(ax_a, "a", 0.015), (ax_b, "b", 0.515), (ax_c, "c", 0.015), (ax_d, "d", 0.515)]:
        bb = ax.get_position()
        fig.text(lx, bb.y1 + 0.025, let, fontsize=10.5, fontweight="bold", ha="left", va="bottom", color="#000000")

    return fig, box_obs, line_segs, markers, bars


def main():
    setup_fonts()
    d = load_all_data()
    print(f"[RECOMPUTED E00f HALF-WIDTHS] CN=+/-{d['q_map'][1]:.2f}, MCI=+/-{d['q_map'][2]:.2f}, AD=+/-{d['q_map'][3]:.2f}")

    # First try with 7.0 pt coverage bar labels; omit if any collision occurs per prompt instruction
    cfg = {"cov_fs": 7.0}
    fig, box_obs, line_segs, markers, bars = build_figure(d, include_cov_labels=True, cfg=cfg)
    issues = check_collisions(fig, box_obs, line_segs, markers, bars)
    if issues and any("c_err" in s or "TEXT_OVERLAP('9" in s or "TEXT_OVERLAP('8" in s for s in issues):
        print(f"[INFO] Coverage value labels collided ({len(issues)} issues); omitting Panel c value labels per spec.")
        plt.close(fig)
        fig, box_obs, line_segs, markers, bars = build_figure(d, include_cov_labels=False, cfg=cfg)
        issues = check_collisions(fig, box_obs, line_segs, markers, bars)

    if issues:
        plt.close(fig)
        raise AssertionError(f"Unresolved layout collisions in Fig 9: {issues}")

    print("[LAYOUT OK] Zero text/bar/marker/line/whisker overlaps and zero clipping across all 4 panels.")
    pdf_path = OUT_DIR / "Fig9.pdf"
    png_path = OUT_DIR / "Fig9.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.1)
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    print(f"[SAVED] {pdf_path} & {png_path} ({FIG_W_IN*25.4:.1f} x {FIG_H_IN*25.4:.1f} mm)")


if __name__ == "__main__":
    main()
