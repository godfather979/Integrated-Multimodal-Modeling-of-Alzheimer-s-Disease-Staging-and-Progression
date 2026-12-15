"""
Combined Publication Figure: Multi-Horizon Forecasting MAE (a-c) + 12-Month MMSE Error Structure,
Stage-Conditional Mondrian Conformal Intervals, Empirical Coverage, and Stage-Stratified MAE (d-g).

Combines Fig. 8 (forecasting MAE across 6/12/24m) and Fig. 9 (forecast error structure & conformal
calibration) into a single deduplicated, non-overlapping 7-panel figure from SSOT (06_paper_tables_and_audit):
  - Eliminates duplicate Model B / Persistence legend (one shared model legend at top covers a-c & g).
  - Separates target-coverage colors (Sky/Teal/Purple in f) from model colors (Blue/Amber/Grey in a-c, g)
    and baseline-stage boxplot colors (CN/MCI/AD in e).
  - Enforces strict pixel-padded collision checking across all text, bars, whiskers, boxplots,
    CI caps, lines, colorbars, and figure edges so zero values overlap.

Outputs: Fig8_9_combined.pdf (vector, embedded fonts) and Fig8_9_combined.png (300 dpi).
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
    COL_CN, COL_MCI, COL_AD, COL_TEAL, COL_SKY, COL_PURPLE,
)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from common.loaders import get_time_axis_df, import_twin_constants, load_and_verify_splits, load_config
from common.metrics import cluster_bootstrap_ci
from 01_cohort_freeze.run import build_anchors_with_history
from 06_paper_tables_and_audit.run_all import build_final_feature_tiers

OUT_DIR = Path(__file__).resolve().parent
MM_TO_IN = 1.0 / 25.4
FIG_W_IN = 178.0 * MM_TO_IN  # ~7.01 in (standard journal two-column width)
FIG_H_IN = 8.05              # generous height across 3 clean rows


def setup_fonts():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.0,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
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
    reg_df = pd.read_csv(E00F_RESULTS / "model_b_regression_final.csv")
    holm_df = pd.read_csv(E00F_RESULTS / "paired_contrasts_holm_final.csv")
    cov_df = pd.read_csv(E00F_RESULTS / "model_b_coverage_final.csv")
    sub_df = pd.read_csv(E00F_RESULTS / "model_b_subgroups_history_final.csv")

    for r in ssot["model_b_regression_test"]:
        sub = reg_df[(reg_df["target"] == r["target"]) & (reg_df["horizon_m"] == r["horizon_m"])].iloc[0]
        assert_close_ssot(f"Reg_{r['target']}_{r['horizon_m']}m", sub["test_mae"], r["test_mae"], 1e-4)

    for r in ssot["model_b_coverage_test"]:
        c_row = cov_df[(cov_df["target"] == r["target"]) & (cov_df["horizon_m"] == r["horizon_m"])].iloc[0]
        assert_close_ssot(f"Cov_{r['target']}_{r['horizon_m']}m", c_row["coverage_pct"], r["coverage_pct"], 0.02)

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

    anc_va12 = build_anchors_with_history(df_va, 12, t2b_cols, cfg["horizon_tolerance_months"]).dropna(
        subset=["future_MMSE", "anchor_MMSE"]
    )
    anc_te12 = build_anchors_with_history(df_te, 12, t2b_cols, cfg["horizon_tolerance_months"]).dropna(
        subset=["future_MMSE", "anchor_MMSE"]
    )
    assert len(anc_te12) == 1135 and anc_te12["subject_id"].nunique() == 266

    reg = CatBoostRegressor()
    reg.load_model(str(PRIVATE_DIR / "e00f_weights/progression_gbm_MMSE_12m_e00f.cbm"))

    # Validation-fitted Mondrian 90% half-widths
    va_res = np.abs(anc_va12["future_MMSE"].values - reg.predict(anc_va12[feat_cols].astype(float)))
    q_map = {}
    for dx in [1, 2, 3]:
        rd = va_res[anc_va12["anchor_dx"].values == dx]
        q_lvl = min(1.0, 0.90 * (len(rd) + 1) / len(rd))
        q_map[dx] = float(np.quantile(rd, q_lvl))

    # Test predictions & residuals
    pred_te = reg.predict(anc_te12[feat_cols].astype(float))
    obs_delta = anc_te12["future_MMSE"].values - anc_te12["anchor_MMSE"].values
    pred_delta = pred_te - anc_te12["anchor_MMSE"].values
    abs_err_model = np.abs(anc_te12["future_MMSE"].values - pred_te)
    abs_err_pers = np.abs(anc_te12["future_MMSE"].values - anc_te12["anchor_MMSE"].values)
    dx_te = anc_te12["anchor_dx"].values
    sid_te = anc_te12["subject_id"].values

    # Panel d: 2-pt binned means (>= 20 anchors) with 95% cluster CIs
    bin_edges = np.arange(-12.5, 8.0, 2.0)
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
        pt, lo, hi = cluster_bootstrap_ci(
            sid_te[m], lambda idx, y=pred_delta[m]: float(np.mean(y[idx])), n_boot=1000, seed=42
        )
        bx = float(np.mean(obs_delta[m]))
        bin_stats.append((bx, pt, lo, hi, cnt))

    tail_shrink = any(abs(pt) < abs(bx) - 0.5 for bx, pt, _, _, _ in bin_stats if abs(bx) >= 3.0)

    # Panel g: 12-month MMSE MAE by stage (Model B vs Persistence) with 95% cluster CIs
    st_sub = sub_df[(sub_df["horizon_m"] == 12) & (sub_df["stratum"].isin(["Stage_CN", "Stage_MCI", "Stage_AD"]))].set_index("stratum")
    stage_mae = []
    for dx, st_key, lbl in [(1, "Stage_CN", "CN"), (2, "Stage_MCI", "MCI"), (3, "Stage_AD", "AD")]:
        m = dx_te == dx
        pm, lm, hm = cluster_bootstrap_ci(sid_te[m], lambda idx, y=abs_err_model[m]: float(np.mean(y[idx])), n_boot=1000, seed=42)
        pp, lp, hp = cluster_bootstrap_ci(sid_te[m], lambda idx, y=abs_err_pers[m]: float(np.mean(y[idx])), n_boot=1000, seed=42)
        assert_close_ssot(f"Stage_{lbl}_mae", pm, float(st_sub.loc[st_key, "model_mae"]), 1e-3)
        assert_close_ssot(f"Stage_{lbl}_pers", pp, float(st_sub.loc[st_key, "persistence_mae"]), 1e-3)
        stage_mae.append((lbl, int(m.sum()), pm, lm, hm, pp, lp, hp))

    return {
        "reg_df": reg_df,
        "h_map": holm_df.set_index("contrast")["holm_p"].to_dict(),
        "cov_df": cov_df,
        "q_map": q_map,
        "obs_delta": obs_delta,
        "pred_delta": pred_delta,
        "bin_stats": bin_stats,
        "dropped_bins": dropped_bins,
        "tail_shrink": tail_shrink,
        "abs_err": abs_err_model,
        "dx_te": dx_te,
        "stage_mae": stage_mae,
    }


def _pad_bbox(bb: Bbox, pad_px: float) -> Bbox:
    return Bbox([[bb.x0 - pad_px, bb.y0 - pad_px], [bb.x1 + pad_px, bb.y1 + pad_px]])


def check_collisions(fig, box_obs, line_segs, markers, bars):
    """Strict pixel-padded bbox collision check across all elements."""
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
        for t in list(ax.texts) + list(ax.get_xticklabels()) + list(ax.get_yticklabels()) + [ax.xaxis.label, ax.yaxis.label, ax.title]:
            add_t(t, ax)
        leg = ax.get_legend()
        if leg is not None:
            for t in leg.get_texts():
                add_t(t, None)
    for leg in fig.legends:
        for t in leg.get_texts():
            add_t(t, None)

    issues = []
    # Check figure edge clipping (allowing small outer margin via savefig tight, but check internal fig_bb)
    for s, _, _, bb in texts:
        if bb.x0 < fig_bb.x0 + 1.0 or bb.x1 > fig_bb.x1 - 1.0 or bb.y0 < fig_bb.y0 + 1.0 or bb.y1 > fig_bb.y1 - 1.0:
            issues.append(f"CLIP('{s}': {tuple(round(v, 1) for v in bb.bounds)} vs {tuple(round(v, 1) for v in fig_bb.bounds)})")

    # Text vs text with +1.5 px pad (enforces >= 3 px gap between any two texts)
    for i in range(len(texts)):
        s1, _, _, b1 = texts[i]
        b1p = _pad_bbox(b1, 1.5)
        for j in range(i + 1, len(texts)):
            s2, _, _, b2 = texts[j]
            b2p = _pad_bbox(b2, 1.5)
            if b1p.overlaps(b2p):
                issues.append(f"TEXT_OVERLAP('{s1}' vs '{s2}')")

    # Bars vs text in same axes
    for ax, rect in bars:
        rbb = rect.get_window_extent(renderer=renderer)
        for s, _, tax, tbb in texts:
            if tax is ax and _pad_bbox(tbb, 1.0).overlaps(rbb):
                issues.append(f"BAR_OVERLAP('{s}')")

    # Markers / CI caps vs text in same axes
    for ax, px, py, tag in markers:
        dp = ax.transData.transform((px, py))
        mbb = Bbox([[dp[0] - 4.0, dp[1] - 4.0], [dp[0] + 4.0, dp[1] + 4.0]])
        for s, _, tax, tbb in texts:
            if tax is ax and _pad_bbox(tbb, 1.0).overlaps(mbb):
                issues.append(f"MARKER_OVERLAP('{s}' vs {tag})")

    # Line segments (half-widths, 90% nominal) vs text
    for ax, x0, y0, x1, y1, tag in line_segs:
        p0 = ax.transData.transform((x0, y0))
        p1 = ax.transData.transform((x1, y1))
        lbb = Bbox([[min(p0[0], p1[0]) - 2.0, min(p0[1], p1[1]) - 2.0], [max(p0[0], p1[0]) + 2.0, max(p0[1], p1[1]) + 2.0]])
        for s, _, tax, tbb in texts:
            if tax is ax and _pad_bbox(tbb, 1.0).overlaps(lbb):
                issues.append(f"LINE_OVERLAP('{s}' vs {tag})")

    # Boxplots (boxes, whiskers, caps) vs text
    for ax, artist_list, tag in box_obs:
        for art in artist_list:
            abb = art.get_window_extent(renderer=renderer)
            for s, _, tax, tbb in texts:
                if tax is ax and _pad_bbox(tbb, 1.5).overlaps(abb):
                    issues.append(f"BOX_OVERLAP('{s}' vs {tag})")

    # Axes tight bounding boxes shouldn't overlap adjacent axes
    ax_bbs = [(i, ax.get_tightbbox(renderer=renderer)) for i, ax in enumerate(fig.axes)]
    for i in range(len(ax_bbs)):
        for j in range(i + 1, len(ax_bbs)):
            # Skip colorbar paired to ax_d if managed separately, check all real panels
            b1 = ax_bbs[i][1]
            b2 = ax_bbs[j][1]
            if b1 is not None and b2 is not None and b1.shrunk(0.99, 0.99).overlaps(b2.shrunk(0.99, 0.99)):
                issues.append(f"AXES_OVERLAP(ax{ax_bbs[i][0]} vs ax{ax_bbs[j][0]})")

    return issues


def build_figure(d):
    fig = plt.figure(figsize=(FIG_W_IN, FIG_H_IN), dpi=300)

    # Row 1: 3-panel multi-horizon MAE (a, b, c)
    row1_y, h1 = 0.722, 0.200
    w1 = 0.228
    ax_a = fig.add_axes([0.075, row1_y, w1, h1])
    ax_b = fig.add_axes([0.415, row1_y, w1, h1])
    ax_c = fig.add_axes([0.750, row1_y, w1, h1])

    # Row 2: Predicted vs observed shrinkage (d) + Absolute error & half-widths (e)
    row2_y, h2 = 0.378, 0.232
    ax_d = fig.add_axes([0.105, row2_y, 0.275, h2])
    ax_e = fig.add_axes([0.585, row2_y, 0.395, h2])

    # Row 3: Empirical conformal coverage (f) + Stage-stratified 12m MMSE MAE (g)
    row3_y, h3 = 0.062, 0.212
    ax_f = fig.add_axes([0.105, row3_y, 0.395, h3])
    ax_g = fig.add_axes([0.605, row3_y, 0.375, h3])

    bars, markers, line_segs, box_obs = [], [], [], []
    reg_df, h_map = d["reg_df"], d["h_map"]

    # =========================================================================
    # ROW 1 (a, b, c): Multi-horizon forecasting MAE
    # =========================================================================
    specs_r1 = [
        (ax_a, "MMSE", "MMSE MAE (points)", "a"),
        (ax_b, "CDGLOBAL", "CDR-Global MAE (score)", "b"),
        (ax_c, "TOTSCORE", "ADAS-Cog 11 MAE (points)", "c"),
    ]
    horizons = [6, 12, 24]
    xr = np.arange(len(horizons), dtype=float)
    wr = 0.26

    print("=== VERIFIED PLOTTED VALUES (a-c: Multi-horizon MAE) ===")
    for ax, tgt, ylabel, ltr in specs_r1:
        sub = reg_df[reg_df["target"] == tgt].set_index("horizon_m").loc[horizons]
        mae_m = sub["test_mae"].values
        err_lo = mae_m - sub["ci_lo"].values
        err_hi = sub["ci_hi"].values - mae_m
        mae_p = sub["persistence_mae"].values
        mae_s = sub["slope_mae"].values
        for h, mm, mp, ms in zip(horizons, mae_m, mae_p, mae_s):
            print(f"  {tgt} {h}m: ModelB={mm:.4f}, Pers={mp:.4f}, Slope={ms:.4f}")

        b1 = ax.bar(
            xr - wr, mae_m, width=wr, color=COL_CN, edgecolor="#222222", lw=0.6,
            yerr=[err_lo, err_hi], error_kw={"ecolor": "#111111", "lw": 0.8, "capsize": 2.2}, zorder=2,
        )
        b2 = ax.bar(
            xr, mae_p, width=wr, color=COL_MCI, edgecolor="#222222", lw=0.6, hatch="//", zorder=2,
        )
        # Solid opaque muted gray so no background grid bleeds through
        b3 = ax.bar(
            xr + wr, mae_s, width=wr, color="#B8B8B8", edgecolor="#222222", lw=0.6, hatch="..", zorder=2,
        )
        bars.extend([(ax, p) for p in b1.patches + b2.patches + b3.patches])

        y_top_max = float(np.max(mae_s))
        for xi, h, ytop in zip(xr, horizons, sub["ci_hi"].values):
            markers.append((ax, xi - wr, ytop, f"{ltr}_ci_{h}"))
            hp = float(h_map[f"{tgt}@{h}m vs Persistence"])
            if hp < 0.05:
                tag = "**" if hp < 0.01 else "*"
                ax.text(
                    xi - wr, ytop + 0.045 * y_top_max, tag,
                    ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=COL_CN, zorder=4,
                )

        ax.set_xticks(xr)
        ax.set_xticklabels([f"{h} mo\n(n={int(sub.loc[h, 'n_anchors'])})" for h in horizons], fontsize=7.2)
        ax.set_ylabel(ylabel, fontsize=8.3, labelpad=3)
        ax.set_ylim(0, y_top_max * 1.16)
        ax.set_xlim(-0.52, 2.52)
        ax.grid(False)

    # Significance note placed cleanly in open upper-left of Panel c
    ax_c.text(
        0.04, 0.96, "* $p_{\\mathrm{Holm}} < 0.05$\n** $p_{\\mathrm{Holm}} < 0.01$\n(vs. persistence)",
        transform=ax_c.transAxes, ha="left", va="top", fontsize=6.6, color="#333333",
    )

    # Single unified model legend centered cleanly at the very top of the figure (applies to a-c & g!)
    model_handles = [
        Patch(facecolor=COL_CN, edgecolor="#222222", lw=0.6, label="Model B (CatBoost)"),
        Patch(facecolor=COL_MCI, edgecolor="#222222", lw=0.6, hatch="//", label="Persistence (no change)"),
        Patch(facecolor="#B8B8B8", edgecolor="#222222", lw=0.6, hatch="..", label="Linear slope (panels a\u2013c)"),
    ]
    fig.legend(
        handles=model_handles, loc="upper center", bbox_to_anchor=(0.515, 0.992), ncol=3,
        frameon=False, fontsize=7.6, handlelength=1.4, columnspacing=1.3, handletextpad=0.4,
    )

    # =========================================================================
    # ROW 2 LEFT (d): Predicted vs Observed 12-mo MMSE change (N = 1,135)
    # =========================================================================
    obs_d, pred_d = d["obs_delta"], d["pred_delta"]
    x_edges = np.arange(-12.5, 8.5, 1.0)
    y_edges = np.arange(-12.5, 8.5, 0.5)
    cmap_vis = LinearSegmentedColormap.from_list("BluesVis", plt.cm.Blues(np.linspace(0.24, 0.96, 256)))
    vmax_h = max(100, int(np.histogram2d(obs_d, pred_d, bins=[x_edges, y_edges])[0].max()))
    hist_res = ax_d.hist2d(
        obs_d, pred_d, bins=[x_edges, y_edges], cmap=cmap_vis,
        norm=LogNorm(vmin=1, vmax=vmax_h), cmin=1, zorder=1,
    )
    ax_d.set_xlim(-12.5, 7.5)
    ax_d.set_ylim(-12.5, 7.5)
    ax_d.set_aspect("equal", adjustable="box")
    fig.canvas.draw()
    db = ax_d.get_position()
    cax = fig.add_axes([db.x1 + 0.010, db.y0 + 0.012, 0.013, db.height - 0.024])
    cbar = fig.colorbar(hist_res[3], cax=cax)
    cbar.set_ticks([1, 3, 10, 30, 100])
    cbar.set_ticklabels(["1", "3", "10", "30", "100"])
    cbar.ax.minorticks_off()
    cbar.ax.tick_params(labelsize=6.8, width=0.5, length=2.0)
    cbar.set_label("Anchors", fontsize=7.8, labelpad=2.5)

    ax_d.axhline(0.0, color="#CCCCCC", lw=0.7, zorder=2)
    ax_d.axvline(0.0, color="#CCCCCC", lw=0.7, zorder=2)
    ax_d.plot([-12.5, 7.5], [-12.5, 7.5], "--", color="#222222", lw=0.9, zorder=3)

    for bx, pt, lo, hi, cnt in d["bin_stats"]:
        ax_d.errorbar(
            bx, pt, yerr=[[pt - lo], [hi - pt]],
            fmt="o", color="#111111", ecolor="#111111", ms=3.3, elinewidth=0.9, capsize=2.0, zorder=4,
        )
        markers.append((ax_d, bx, pt, f"d_bin_{bx:.1f}"))
        markers.append((ax_d, bx, hi, f"d_hi_{bx:.1f}"))
        markers.append((ax_d, bx, lo, f"d_lo_{bx:.1f}"))

    if d["tail_shrink"]:
        ax_d.text(-11.8, 6.4, "Predictions shrink\ntoward zero", va="top", ha="left", fontsize=7.2, color="#333333")
    ax_d.set_xticks([-10, -5, 0, 5])
    ax_d.set_yticks([-10, -5, 0, 5])
    ax_d.set_xlabel("Observed 12-mo MMSE change (pts)", fontsize=8.3, labelpad=3)
    ax_d.set_ylabel("Predicted 12-mo MMSE change (pts)", fontsize=8.3, labelpad=3)
    ax_d.grid(False)

    leg_d_handles = [
        Line2D([0], [0], color="#222222", ls="--", lw=0.9, label="y = x"),
        Line2D([0], [0], color="#111111", marker="o", ls="none", ms=3.5, label="2-pt bin mean (95% CI)"),
    ]
    ax_d.legend(
        handles=leg_d_handles, loc="lower center", bbox_to_anchor=(0.50, 1.015), ncol=2,
        frameon=False, fontsize=7.3, handlelength=1.3, columnspacing=0.8, handletextpad=0.3,
    )

    # =========================================================================
    # ROW 2 RIGHT (e): Absolute error boxplots vs validation 90% half-widths
    # =========================================================================
    res_groups = [d["abs_err"][d["dx_te"] == code] for code in [1, 2, 3]]
    bp = ax_e.boxplot(
        res_groups, positions=[1, 2, 3], widths=0.40, patch_artist=True, showfliers=False,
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
    box_obs.append((ax_e, bp["boxes"] + bp["whiskers"] + bp["caps"], "e_boxplot"))

    q_map = d["q_map"]
    print(f"[RECOMPUTED E00f HALF-WIDTHS] CN=\u00b1{q_map[1]:.2f}, MCI=\u00b1{q_map[2]:.2f}, AD=\u00b1{q_map[3]:.2f}")
    for pos, dx in zip([1, 2, 3], [1, 2, 3]):
        q = q_map[dx]
        x_seg_lo, x_seg_hi = pos - 0.24, pos + 0.44
        ax_e.plot([x_seg_lo, x_seg_hi], [q, q], "-", color="#000000", lw=1.6, zorder=5)
        line_segs.append((ax_e, x_seg_lo, q, x_seg_hi, q, f"e_hw_{dx}"))
        # Place concise ±X.XX strictly right of whisker/cap (pos+0.11) and safely above the black segment
        ax_e.text(
            pos + 0.145, q + 0.18, f"\u00b1{q:.2f}",
            ha="left", va="bottom", fontsize=7.6, fontweight="bold", color="#111111", zorder=6,
        )

    ax_e.set_xticks([1, 2, 3])
    ax_e.set_xticklabels([
        f"CN\n(n={int((d['dx_te']==1).sum())})",
        f"MCI\n(n={int((d['dx_te']==2).sum())})",
        f"AD\n(n={int((d['dx_te']==3).sum())})",
    ], fontsize=7.5)
    ax_e.set_xlim(0.45, 3.66)
    ax_e.set_ylim(0, 8.2)
    ax_e.set_yticks([0, 2, 4, 6, 8])
    ax_e.set_ylabel("Absolute error (12-mo MMSE pts)", fontsize=8.3, labelpad=3)
    ax_e.grid(False)
    leg_e = [Line2D([0], [0], color="#000000", lw=1.6, label="90% interval half-width (validation)")]
    ax_e.legend(handles=leg_e, loc="lower center", bbox_to_anchor=(0.50, 1.015), frameon=False, fontsize=7.5)

    # =========================================================================
    # ROW 3 LEFT (f): Empirical 90% conformal interval coverage (distinct target colors)
    # =========================================================================
    cov_df = d["cov_df"]
    xc = np.arange(3, dtype=float)
    w_c = 0.255
    step_c = 0.280  # wider spacing so neighboring 4-char labels ("90.8", "90.9") stay cleanly separated
    ax_f.axhline(90.0, color="#333333", ls="--", lw=0.9, zorder=1)
    line_segs.append((ax_f, -0.56, 90.0, 2.56, 90.0, "f_nom90"))

    cov_specs = [
        ("MMSE", "MMSE", COL_SKY, ""),
        ("CDGLOBAL", "CDR-Global", COL_TEAL, "///"),
        ("TOTSCORE", "ADAS-Cog 11", COL_PURPLE, "xx"),
    ]
    print("=== VERIFIED PLOTTED VALUES (f: Empirical 90% coverage) ===")
    for ti, (tgt, lbl, col, ht) in enumerate(cov_specs):
        sub_c = cov_df[cov_df["target"] == tgt].set_index("horizon_m").loc[horizons]
        vals = sub_c["coverage_pct"].values
        yerr_lo = vals - sub_c["ci_lo_pct"].values
        yerr_hi = sub_c["ci_hi_pct"].values - vals
        bx = xc + (ti - 1) * step_c
        print(f"  {tgt}: {[round(float(v), 2) for v in vals]}")
        b_res = ax_f.bar(
            bx, vals - 80.0, bottom=80.0, width=w_c, color=col, edgecolor="#222222", lw=0.6, hatch=ht, zorder=2,
        )
        ax_f.errorbar(
            bx, vals, yerr=[yerr_lo, yerr_hi], fmt="none", ecolor="#111111", elinewidth=0.75, capsize=2.0, zorder=3,
        )
        bars.extend([(ax_f, p) for p in b_res.patches])
        for xi, v, yh in zip(bx, vals, yerr_hi):
            markers.append((ax_f, xi, v + yh, f"f_err_{tgt}_{xi:.2f}"))
            ax_f.text(xi, v + yh + 0.55, f"{v:.1f}", ha="center", va="bottom", fontsize=6.4, color="#111111")

    ax_f.set_xticks(xc)
    ax_f.set_xticklabels(["6 mo", "12 mo", "24 mo"], fontsize=7.5)
    ax_f.set_xlim(-0.56, 2.56)
    ax_f.set_ylim(80, 100.5)
    ax_f.set_yticks([80, 85, 90, 95, 100])
    ax_f.set_xlabel("Forecast horizon", fontsize=8.3, labelpad=3)
    ax_f.set_ylabel("Empirical coverage (%; starts 80%)", fontsize=8.3, labelpad=2)
    ax_f.grid(False)

    leg_f = [
        Patch(facecolor=COL_SKY, edgecolor="#222222", lw=0.6, label="MMSE"),
        Patch(facecolor=COL_TEAL, edgecolor="#222222", lw=0.6, hatch="///", label="CDR-Global"),
        Patch(facecolor=COL_PURPLE, edgecolor="#222222", lw=0.6, hatch="xx", label="ADAS-Cog 11"),
        Line2D([0], [0], color="#333333", ls="--", lw=0.9, label="90% target"),
    ]
    ax_f.legend(
        handles=leg_f, loc="lower center", bbox_to_anchor=(0.50, 1.015), ncol=4,
        frameon=False, fontsize=7.0, handlelength=1.1, columnspacing=0.65, handletextpad=0.25,
    )

    # =========================================================================
    # ROW 3 RIGHT (g): 12-month MMSE MAE by baseline stage (uses unified top legend!)
    # =========================================================================
    xd = np.arange(3, dtype=float)
    w_g = 0.34
    st_rows = d["stage_mae"]
    m_vals = [r[2] for r in st_rows]
    m_lo = [r[2] - r[3] for r in st_rows]
    m_hi = [r[4] - r[2] for r in st_rows]
    p_vals = [r[5] for r in st_rows]
    p_lo = [r[5] - r[6] for r in st_rows]
    p_hi = [r[7] - r[5] for r in st_rows]

    print("=== VERIFIED PLOTTED VALUES (g: 12-mo MMSE MAE by baseline stage) ===")
    for r in st_rows:
        print(f"  {r[0]} (n={r[1]}): ModelB={r[2]:.4f}, Pers={r[5]:.4f}")

    bm = ax_g.bar(
        xd - w_g / 2, m_vals, width=w_g, color=COL_CN, edgecolor="#222222", lw=0.6,
        yerr=[m_lo, m_hi], error_kw={"ecolor": "#111111", "lw": 0.8, "capsize": 2.2}, zorder=2,
    )
    bp_bar = ax_g.bar(
        xd + w_g / 2, p_vals, width=w_g, color=COL_MCI, edgecolor="#222222", lw=0.6, hatch="//",
        yerr=[p_lo, p_hi], error_kw={"ecolor": "#111111", "lw": 0.8, "capsize": 2.2}, zorder=2,
    )
    bars.extend([(ax_g, p) for p in bm.patches + bp_bar.patches])
    for xi, mv, mh, pv, ph in zip(xd, m_vals, m_hi, p_vals, p_hi):
        markers.append((ax_g, xi - w_g / 2, mv + mh, f"g_m_hi_{xi}"))
        markers.append((ax_g, xi + w_g / 2, pv + ph, f"g_p_hi_{xi}"))
        ax_g.text(xi - w_g / 2, mv + mh + 0.08, f"{mv:.2f}", ha="center", va="bottom", fontsize=7.4, color="#111111")
        ax_g.text(xi + w_g / 2, pv + ph + 0.08, f"{pv:.2f}", ha="center", va="bottom", fontsize=7.4, color="#111111")

    ax_g.set_xticks(xd)
    ax_g.set_xticklabels([f"{r[0]}\n(n={r[1]})" for r in st_rows], fontsize=7.5)
    ax_g.set_xlim(-0.55, 2.55)
    ax_g.set_ylim(0, 3.30)
    ax_g.set_yticks([0.0, 1.0, 2.0, 3.0])
    ax_g.set_xlabel("Baseline stage (12-mo MMSE)", fontsize=8.3, labelpad=3)
    ax_g.set_ylabel("12-month MMSE MAE (points)", fontsize=8.3, labelpad=3)
    ax_g.grid(False)
    # Subtle reference label showing shared series (no duplicated Model B/Persistence legend!)
    ax_g.text(
        0.50, 1.03, "Colors match Model B & Persistence legend above",
        transform=ax_g.transAxes, ha="center", va="bottom", fontsize=6.8, style="italic", color="#555555",
    )

    # =========================================================================
    # Panel letters a-g bold lowercase Arial top-left OUTSIDE each axes
    # =========================================================================
    fig.canvas.draw()
    panel_specs = [
        (ax_a, "a", 0.015, row1_y + h1 + 0.015),
        (ax_b, "b", 0.345, row1_y + h1 + 0.015),
        (ax_c, "c", 0.680, row1_y + h1 + 0.015),
        (ax_d, "d", 0.015, row2_y + h2 + 0.020),
        (ax_e, "e", 0.505, row2_y + h2 + 0.020),
        (ax_f, "f", 0.015, row3_y + h3 + 0.022),
        (ax_g, "g", 0.525, row3_y + h3 + 0.022),
    ]
    for _, let, lx, ly in panel_specs:
        fig.text(lx, ly, let, fontsize=10.5, fontweight="bold", ha="left", va="bottom", color="#000000")

    return fig, box_obs, line_segs, markers, bars


def main():
    setup_fonts()
    d = load_all_data()
    fig, box_obs, line_segs, markers, bars = build_figure(d)
    issues = check_collisions(fig, box_obs, line_segs, markers, bars)
    if issues:
        print("[COLLISION DIAGNOSTIC]")
        for it in issues:
            print(" ", it)
        plt.close(fig)
        raise AssertionError(f"Layout collision check failed with {len(issues)} issues")

    print("[LAYOUT OK] Zero text, bar, marker, line, boxplot, or axes overlaps and zero clipping.")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = OUT_DIR / "Fig8_9_combined.pdf"
    png_path = OUT_DIR / "Fig8_9_combined.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.08)
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"[SAVED] {pdf_path} & {png_path} ({FIG_W_IN*25.4:.1f} x {FIG_H_IN*25.4:.1f} mm)")


if __name__ == "__main__":
    main()
