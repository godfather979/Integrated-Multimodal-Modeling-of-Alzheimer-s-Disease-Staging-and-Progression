"""
experiments/figures/Fig03_cohort/make_fig.py
=============================================
Generates publication-ready Figure 3 (Cohort Characteristics, 174 mm wide, 2x3 panels)
and aggregate-only source data (data/fig3_data.csv) from filtered ADNI visits
(exclude_time_axis == 0, non-null DIAGNOSIS).

PRIVACY GUARANTEE:
- Never reads or copies anything from experiments/cached_predictions/.
- Exports ONLY aggregate statistics / histogram bin counts to data/fig3_data.csv.
  Zero participant IDs and zero per-subject/per-visit rows are saved.

VERIFICATION GUARANTEE:
- Explicitly checks computed cohort metrics against the manuscript verification targets
  and prints loud [VERIFY OK] / [VERIFY MISMATCH] diagnostics WITHOUT altering data.
"""

from __future__ import annotations
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FIG_DIR = Path(__file__).resolve().parent
DATA_OUT_DIR = FIG_DIR / "data"
EXP_DIR = FIG_DIR.parent.parent  # experiments/
sys.path.insert(0, str(EXP_DIR))

from common.loaders import load_config

SEED = 42
N_BOOT = 1000

# Publication typography & embedded vector font settings (Arial primary, Helvetica fallback)
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8.5,
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "pdf.fonttype": 42,       # TrueType embedded fonts in PDF
    "ps.fonttype": 42,
    "axes.linewidth": 0.6,    # >= 0.3 pt
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "lines.linewidth": 0.9,
    "patch.linewidth": 0.6,
})

# Okabe-Ito colour-blind-safe palette with greyscale-safe hatches (>= 4.5:1 text contrast on white)
DX_SPEC = [
    (1, "CN", "#0072B2", ""),       # Blue, solid
    (2, "MCI", "#E69F00", "//"),    # Orange, diagonal hatch
    (3, "AD", "#D55E00", "xx"),     # Vermilion, cross hatch
]


def true_genotype_to_apoe4_count(geno) -> float:
    """Correct APOE parser splitting on '/', '_', ',', and whitespace; returns NaN if missing/invalid."""
    if pd.isna(geno):
        return np.nan
    s = str(geno).strip()
    if s == "" or s.lower() in {"nan", "none", "unknown", "na", "null"}:
        return np.nan
    tokens = [t.strip() for t in re.split(r"[,/_|\s-]+", s) if t.strip() != ""]
    if not tokens or not all(t in {"2", "3", "4"} for t in tokens):
        return np.nan
    return float(sum(1 for t in tokens if t == "4"))


def cluster_bootstrap_proportion_ci(
    subject_ids: np.ndarray,
    indicators: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> Tuple[float, float, float]:
    """Patient-cluster bootstrap (resample unique subject_ids) for binary prevalence."""
    rng = np.random.default_rng(seed)
    unique_sids = np.unique(subject_ids)
    n_subs = len(unique_sids)
    # Vectorized sufficient stats per subject: (sum_events, count_rows)
    df_tmp = pd.DataFrame({"sid": subject_ids, "y": indicators.astype(float)})
    grp = df_tmp.groupby("sid", sort=True)["y"].agg(["sum", "count"])
    sums = grp["sum"].values
    cnts = grp["count"].values
    pt = float(sums.sum() / cnts.sum())

    boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n_subs, size=n_subs)
        boots[b] = sums[idx].sum() / cnts[idx].sum()
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return pt, float(lo), float(hi)


def compute_box_stats(vals: np.ndarray) -> dict:
    """Compute boxplot summary (median, Q1, Q3, 1.5*IQR whiskers clipped to data) without storing raw points."""
    q1, med, q3 = np.percentile(vals, [25, 50, 75])
    iqr = q3 - q1
    whislo_cand = q1 - 1.5 * iqr
    whishi_cand = q3 + 1.5 * iqr
    wlo = float(np.min(vals[vals >= whislo_cand])) if np.any(vals >= whislo_cand) else float(q1)
    whi = float(np.max(vals[vals <= whishi_cand])) if np.any(vals <= whishi_cand) else float(q3)
    return {
        "n": int(len(vals)),
        "mean": float(np.mean(vals)),
        "sd": float(np.std(vals, ddof=1)),
        "median": float(med),
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(iqr),
        "whislo": wlo,
        "whishi": whi,
        "min": float(np.min(vals)),
        "max": float(np.max(vals)),
    }


def verify_against_targets(stats: dict) -> List[dict]:
    """Fail-loudly diagnostic checks comparing computed filtered cohort stats vs verification targets."""
    checks = []

    def add_check(name: str, expected: str, observed: float, target: float, tol: float, note: str = ""):
        diff = observed - target
        status = "PASS" if abs(diff) <= tol else "MISMATCH"
        row = {
            "section": "verify",
            "panel": "audit",
            "group_or_bin": name,
            "n": "",
            "metric_1": f"expected={expected}",
            "value_1": round(target, 4),
            "value_2": round(observed, 4),
            "extra": f"status={status}; diff={diff:+.4f}; tol={tol}; {note}",
        }
        checks.append(row)
        tag = "[VERIFY OK      ]" if status == "PASS" else "[VERIFY MISMATCH]"
        print(f"  {tag} {name:<36} | target={target:.4f} | observed={observed:.4f} | {note}")

    for _, lbl, _, _ in DX_SPEC:
        add_check(f"N_{lbl}", str(stats["expected_n"][lbl]), stats["dx_n"][lbl], stats["expected_n"][lbl], 0.0, "exact consultation count")
        em, es = stats["expected_mmse"][lbl]
        add_check(f"MMSE_mean_{lbl}", f"{em:.1f}", stats["mmse_raw"][lbl]["mean"], em, 0.05, "raw MMSE column")
        add_check(f"MMSE_sd_{lbl}", f"{es:.1f}", stats["mmse_raw"][lbl]["sd"], es, 0.05, "raw MMSE column")
        ea = stats["expected_apoe"][lbl]
        add_check(f"APOE4_bl_subj_corrected_pct_{lbl}", f"{ea:.1f}%", stats["apoe_obs"][lbl]["pct"], ea, 0.05, "corrected APOE baseline participant observed (vs all-cons table)")
        add_check(f"APOE4_allcons_pct_{lbl}", f"{ea:.1f}%", stats["apoe_allcons"][lbl]["pct"], ea, 0.05, "ADNIMERGE APOE4 >= 1 / N_total_DX (NaN in denom)")

    add_check("Visits_median", "6.0", stats["vc_median"], 6.0, 0.05, "per participant")
    add_check("Visits_mean", "6.94", stats["vc_mean"], 6.94, 0.01, "per participant")
    add_check("Visits_sd", "4.99", stats["vc_sd"], 4.99, 0.01, "per participant")
    add_check("Visits_single_pct", "12.9%", stats["vc_single_pct"], 12.9, 0.05, "vc == 1 across 3,034 subjects")
    add_check("Visits_gt10_pct", "18.4%", stats["vc_gt10_pct"], 18.4, 0.05, "vc > 10 across 3,034 subjects")

    add_check("Interval_1_3mo_pct", "24.9%", stats["dt_bins_pct"]["1-3 mo"], 24.9, 0.1, "1<=dt<=3 across 18,009 diffs")
    add_check("Interval_exact_6mo_pct", "40.7%", stats["dt_exact6_pct"], 40.7, 0.1, "exact dt==6; binned 4-8mo is 45.24%")
    add_check("Interval_exact_12mo_pct", "17.3%", stats["dt_exact12_pct"], 17.3, 0.1, "exact dt==12; binned 9-12mo is 20.94%")
    add_check("Interval_gt24mo_pct", "11.2%", stats["dt_bins_pct"][">24 mo"], 11.2, 0.1, "dt > 24 across 18,009 diffs")
    return checks


def main():
    DATA_OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    parquet_path = Path(cfg["paths"]["repo_root"]) / "NetMAHIB_Paper" / "experiments" / "06_paper_tables_and_audit" / "data" / "unified_visits_final.parquet"

    # Load unified_visits_final.parquet without altering MMSE vs MMSCORE raw audit columns
    df_raw = pd.read_parquet(parquet_path)
    df = df_raw[(df_raw["exclude_time_axis"] == 0) & df_raw["DIAGNOSIS"].notna()].copy()
    assert len(df) == 21055, f"Unexpected consultation N={len(df)}"
    assert df["subject_id"].nunique() == 3034, f"Unexpected participant N={df['subject_id'].nunique()}"

    agg_rows: List[dict] = []
    mmse_raw_data: List[np.ndarray] = []
    cdrsb_data: List[np.ndarray] = []
    age_data: List[np.ndarray] = []

    stats = {
        "dx_n": {},
        "mmse_raw": {},
        "apoe_obs": {},
        "apoe_allcons": {},
        "expected_n": {"CN": 8425, "MCI": 8363, "AD": 4267},
        "expected_mmse": {"CN": (29.0, 1.2), "MCI": (27.6, 2.2), "AD": (22.3, 4.5)},
        "expected_apoe": {"CN": 23.2, "MCI": 37.7, "AD": 59.8},
    }

    # --- Panels a, b, c computed by diagnosis ---
    for dx_code, dx_lbl, _, _ in DX_SPEC:
        sub = df[df["DIAGNOSIS"] == dx_code]
        stats["dx_n"][dx_lbl] = int(len(sub))

        # Panel a: MMSE (raw ADNIMERGE MMSE column matching Table 2 & main.tex)
        mm_vals = sub["MMSE"].dropna().values.astype(float)
        mmse_raw_data.append(mm_vals)
        mm_st = compute_box_stats(mm_vals)
        stats["mmse_raw"][dx_lbl] = mm_st
        agg_rows.append({
            "section": "panel_a_mmse", "panel": "a", "group_or_bin": dx_lbl, "n": mm_st["n"],
            "metric_1": "mean_sd_med_q1_q3_wlo_whi",
            "value_1": round(mm_st["mean"], 4), "value_2": round(mm_st["sd"], 4),
            "extra": f"med={mm_st['median']:.2f}; q1={mm_st['q1']:.2f}; q3={mm_st['q3']:.2f}; wlo={mm_st['whislo']:.2f}; whi={mm_st['whishi']:.2f}; total_dx_n={len(sub)}",
        })

        # Panel b: CDR-SB
        cd_vals = sub["CDRSB"].dropna().values.astype(float)
        cdrsb_data.append(cd_vals)
        cd_st = compute_box_stats(cd_vals)
        agg_rows.append({
            "section": "panel_b_cdrsb", "panel": "b", "group_or_bin": dx_lbl, "n": cd_st["n"],
            "metric_1": "mean_sd_med_q1_q3_wlo_whi",
            "value_1": round(cd_st["mean"], 4), "value_2": round(cd_st["sd"], 4),
            "extra": f"med={cd_st['median']:.2f}; q1={cd_st['q1']:.2f}; q3={cd_st['q3']:.2f}; wlo={cd_st['whislo']:.2f}; whi={cd_st['whishi']:.2f}",
        })

        # Panel c: Age (entry_age matching Table 2: 72.1/72.6/74.3)
        ag_vals = sub["entry_age"].dropna().values.astype(float)
        age_data.append(ag_vals)
        ag_st = compute_box_stats(ag_vals)
        agg_rows.append({
            "section": "panel_c_age", "panel": "c", "group_or_bin": dx_lbl, "n": ag_st["n"],
            "metric_1": "mean_sd_med_q1_q3_wlo_whi",
            "value_1": round(ag_st["mean"], 4), "value_2": round(ag_st["sd"], 4),
            "extra": f"med={ag_st['median']:.2f}; q1={ag_st['q1']:.2f}; q3={ag_st['q3']:.2f}; wlo={ag_st['whislo']:.2f}; whi={ag_st['whishi']:.2f}",
        })

        # Record legacy all-consultation ADNIMERGE APOE4>=1 (NaN treated as 0) for audit traceability
        n_car_all = int((sub["APOE4"].fillna(-1).values >= 1).sum())
        stats["apoe_allcons"][dx_lbl] = {"n": int(len(sub)), "pct": float(n_car_all / len(sub) * 100.0)}

    # --- Panel d: Corrected APOE e4 carrier prevalence PER PARTICIPANT AT BASELINE ---
    df["apoe4_corrected"] = df["GENOTYPE"].apply(true_genotype_to_apoe4_count).fillna(df["APOE4"])
    df_bl_subj = (
        df.sort_values(["subject_id", "visit_month"])
        .groupby("subject_id", as_index=False)
        .first()
    )
    apoe_obs_pcts, apoe_obs_lo, apoe_obs_hi, apoe_obs_ns = [], [], [], []
    for dx_code, dx_lbl, _, _ in DX_SPEC:
        s_all = df_bl_subj[df_bl_subj["DIAGNOSIS"] == dx_code]
        s_obs = s_all[s_all["apoe4_corrected"].notna()]
        n_miss = int(s_all["apoe4_corrected"].isna().sum())
        pt_obs, lo_obs, hi_obs = cluster_bootstrap_proportion_ci(
            s_obs["subject_id"].values, (s_obs["apoe4_corrected"].values >= 1).astype(int)
        )
        apoe_obs_pcts.append(pt_obs * 100.0)
        apoe_obs_lo.append((pt_obs - lo_obs) * 100.0)
        apoe_obs_hi.append((hi_obs - pt_obs) * 100.0)
        apoe_obs_ns.append(int(len(s_obs)))
        stats["apoe_obs"][dx_lbl] = {"n": int(len(s_obs)), "missing": n_miss, "pct": pt_obs * 100.0, "lo": lo_obs * 100.0, "hi": hi_obs * 100.0}
        agg_rows.append({
            "section": "panel_d_apoe4_bl_participant_corrected", "panel": "d", "group_or_bin": dx_lbl, "n": int(len(s_obs)),
            "metric_1": "pct_95ci_cluster_boot",
            "value_1": round(pt_obs * 100.0, 2), "value_2": round((hi_obs - lo_obs) * 100.0, 2),
            "extra": f"ci=[{lo_obs*100:.2f}%, {hi_obs*100:.2f}%]; total_bl_subj={len(s_all)}; missing_geno={n_miss}; legacy_all_cons={stats['apoe_allcons'][dx_lbl]['pct']:.2f}%",
        })

    # --- Panel e: Consultations per participant ---
    vc = df.groupby("subject_id")["DIAGNOSIS"].count().values
    stats["vc_median"] = float(np.median(vc))
    stats["vc_mean"] = float(np.mean(vc))
    stats["vc_sd"] = float(np.std(vc, ddof=1))
    stats["vc_single_pct"] = float(np.mean(vc == 1) * 100.0)
    stats["vc_gt10_pct"] = float(np.mean(vc > 10) * 100.0)
    vc_vals, vc_counts = np.unique(vc, return_counts=True)
    for k_vis, cnt in zip(vc_vals, vc_counts):
        agg_rows.append({
            "section": "panel_e_visits_per_subj_hist", "panel": "e", "group_or_bin": f"visits={int(k_vis)}",
            "n": int(cnt), "metric_1": "pct_of_participants",
            "value_1": round(float(cnt / len(vc) * 100.0), 3), "value_2": int(k_vis),
            "extra": f"median={stats['vc_median']:.1f}; mean={stats['vc_mean']:.2f}; sd={stats['vc_sd']:.2f}",
        })

    # --- Panel f: Follow-up interval between consecutive visits ---
    df_sorted = df.sort_values(["subject_id", "visit_month"])
    dts = df_sorted.groupby("subject_id")["visit_month"].diff().dropna().values.astype(float)
    interval_bins = [
        ("1-3 mo", (dts >= 1) & (dts <= 3)),
        ("~6 mo\n(4-8)", (dts >= 4) & (dts <= 8)),
        ("~12 mo\n(9-12)", (dts >= 9) & (dts <= 12)),
        ("13-24 mo", (dts >= 13) & (dts <= 24)),
        (">24 mo", dts > 24),
    ]
    bin_labels, bin_counts, bin_pcts = [], [], []
    stats["dt_bins_pct"] = {}
    for lbl, mask in interval_bins:
        c = int(np.sum(mask))
        p = float(c / len(dts) * 100.0)
        clean_lbl = lbl.replace("\n", " ")
        bin_labels.append(lbl)
        bin_counts.append(c)
        bin_pcts.append(p)
        key_clean = clean_lbl.split(" (")[0]
        stats["dt_bins_pct"][key_clean] = p
        agg_rows.append({
            "section": "panel_f_followup_intervals", "panel": "f", "group_or_bin": clean_lbl,
            "n": c, "metric_1": "pct_of_consecutive_intervals",
            "value_1": round(p, 2), "value_2": len(dts),
            "extra": f"exact_6mo={np.mean(dts==6)*100:.2f}%; exact_12mo={np.mean(dts==12)*100:.2f}%",
        })
    assert sum(bin_counts) == len(dts), f"Interval bins sum {sum(bin_counts)} != {len(dts)}"
    stats["dt_exact6_pct"] = float(np.mean(dts == 6) * 100.0)
    stats["dt_exact12_pct"] = float(np.mean(dts == 12) * 100.0)

    print("=== Cohort Verification Audit (Filtered N=21,055 / 3,034 subjects) ===")
    verify_rows = verify_against_targets(stats)
    agg_rows.extend(verify_rows)

    pd.DataFrame(agg_rows).to_csv(DATA_OUT_DIR / "fig3_data.csv", index=False)

    # =========================================================================
    # PLOT: 174 mm wide (6.8504 in), 2 rows x 3 columns, panels a-f
    # =========================================================================
    fig_w = 174.0 / 25.4
    fig_h = 118.0 / 25.4
    fig, axes = plt.subplots(2, 3, figsize=(fig_w, fig_h), dpi=300)
    plt.subplots_adjust(left=0.085, right=0.985, top=0.93, bottom=0.11, wspace=0.35, hspace=0.41)

    dx_colors = [x[2] for x in DX_SPEC]
    dx_hatches = [x[3] for x in DX_SPEC]
    dx_names = [x[1] for x in DX_SPEC]

    def style_ax(ax, letter: str):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(False)
        ax.text(-0.16, 1.07, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left", color="black")

    def draw_dx_boxplot(ax, data_list: List[np.ndarray], ylabel: str, letter: str, symlog: bool = False):
        bp = ax.boxplot(
            data_list,
            positions=[1, 2, 3],
            widths=0.52,
            patch_artist=True,
            showfliers=False,
            whis=1.5,
            medianprops={"color": "black", "linewidth": 1.4},
            whiskerprops={"color": "black", "linewidth": 0.8},
            capprops={"color": "black", "linewidth": 0.8},
            boxprops={"edgecolor": "black", "linewidth": 0.8},
        )
        for patch, col, h in zip(bp["boxes"], dx_colors, dx_hatches):
            patch.set_facecolor(col)
            patch.set_alpha(0.82)
            if h:
                patch.set_hatch(h)
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels([f"{nm}\n(n={len(d):,})" for nm, d in zip(dx_names, data_list)])
        ax.set_ylabel(ylabel)
        if symlog:
            ax.set_yscale("symlog", linthresh=0.5)
            ax.set_yticks([0, 0.5, 1, 2, 5, 10, 18])
            ax.set_yticklabels(["0", "0.5", "1", "2", "5", "10", "18"])
            ax.set_ylim(-0.08, 20.0)
        style_ax(ax, letter)

    # Panel a: MMSE
    draw_dx_boxplot(axes[0, 0], mmse_raw_data, "MMSE score (0–30)", "a")
    axes[0, 0].set_ylim(10.0, 31.5)

    # Panel b: CDR-SB (symlog for zero-inflated CN + wide AD range)
    draw_dx_boxplot(axes[0, 1], cdrsb_data, "CDR Sum of Boxes (symlog)", "b", symlog=True)

    # Panel c: Age
    draw_dx_boxplot(axes[0, 2], age_data, "Baseline entry age (years)", "c")
    axes[0, 2].set_ylim(51.0, 95.0)

    # Panel d: APOE e4 carrier prevalence with 95% patient-cluster bootstrap CIs
    ax_d = axes[1, 0]
    bars_d = ax_d.bar(
        [1, 2, 3], apoe_obs_pcts, width=0.55,
        color=dx_colors, edgecolor="black", linewidth=0.8, alpha=0.85,
        yerr=[apoe_obs_lo, apoe_obs_hi],
        error_kw={"ecolor": "black", "elinewidth": 0.9, "capsize": 3.0, "capthick": 0.9},
    )
    for b, h in zip(bars_d, dx_hatches):
        if h:
            b.set_hatch(h)
    for x, pct, hi in zip([1, 2, 3], apoe_obs_pcts, apoe_obs_hi):
        ax_d.text(x, pct + hi + 2.0, f"{pct:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="black")
    ax_d.set_xticks([1, 2, 3])
    ax_d.set_xticklabels([f"{nm}\n(n={n_obs:,})" for nm, n_obs in zip(dx_names, apoe_obs_ns)])
    ax_d.set_ylabel("APOE ε4 carriers (%)")
    ax_d.set_ylim(0, 82)
    style_ax(ax_d, "d")

    # Panel e: Number of consultations per participant
    ax_e = axes[1, 1]
    max_v = int(np.max(vc))
    bins_e = np.arange(0.5, max_v + 1.5, 1.0)
    ax_e.hist(vc, bins=bins_e, color="#56B4E9", edgecolor="black", linewidth=0.5, alpha=0.88)
    ax_e.axvline(stats["vc_median"], color="black", linestyle="--", linewidth=1.2)
    ax_e.text(
        0.96, 0.93,
        f"Median = {stats['vc_median']:.1f}\nMean = {stats['vc_mean']:.2f} ± {stats['vc_sd']:.2f}\nN = {len(vc):,} subjects",
        transform=ax_e.transAxes, ha="right", va="top", fontsize=8.0, color="black",
        bbox={"facecolor": "white", "edgecolor": "#CCCCCC", "boxstyle": "round,pad=0.25", "linewidth": 0.5},
    )
    ax_e.set_xlabel("Consultations per participant")
    ax_e.set_ylabel("Participants (n)")
    ax_e.set_xlim(0.2, max_v + 1.0)
    style_ax(ax_e, "e")

    # Panel f: Follow-up intervals between consecutive visits
    ax_f = axes[1, 2]
    x_f = np.arange(len(bin_labels))
    short_f_labels = ["1–3\nmo", "~6\nmo", "~12\nmo", "13–24\nmo", ">24\nmo"]
    bars_f = ax_f.bar(x_f, bin_pcts, width=0.58, color="#009E73", edgecolor="black", linewidth=0.8, alpha=0.85)
    hatches_f = ["", "///", "...", "\\\\\\", "xxx"]
    for b, h in zip(bars_f, hatches_f):
        if h:
            b.set_hatch(h)
    for xf, p in zip(x_f, bin_pcts):
        ax_f.text(xf, p + 1.3, f"{p:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="black")
    ax_f.set_xticks(x_f)
    ax_f.set_xticklabels(short_f_labels, fontsize=8.0)
    ax_f.set_ylabel("Consecutive visit pairs (%)")
    ax_f.set_ylim(0, 56)
    style_ax(ax_f, "f")

    fig.savefig(FIG_DIR / "Fig3.pdf", format="pdf")
    fig.savefig(FIG_DIR / "Fig3.png", format="png", dpi=300)
    plt.close(fig)
    print(f"Saved: {FIG_DIR / 'Fig3.pdf'}, {FIG_DIR / 'Fig3.png'}, and {DATA_OUT_DIR / 'fig3_data.csv'}")


if __name__ == "__main__":
    main()
