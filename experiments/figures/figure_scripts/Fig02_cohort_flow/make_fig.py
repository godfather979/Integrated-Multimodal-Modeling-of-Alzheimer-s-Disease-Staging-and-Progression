"""
Fig. 2: Cohort construction & dual split flow (Main 70/15/15 & E09 Phase Enrollment Holdout).
Reads exact aggregate counts from split_manifest.csv, phase_split_accounting.csv, and unified_visits_final.parquet.
"""
from __future__ import annotations
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _fig_style import (
    apply_journal_style, W_DOUBLE_IN, save_pub_fig,
    E00F_PARQUET, PRIVATE_DIR, E09_RESULTS, COL_CN, COL_AD, COL_TEAL, COL_MUTED,
)

OUT_DIR = Path(__file__).resolve().parent


def draw_box(ax, cx, cy, w, h, text, fc="#F7F9FB", ec="#333333", lw=0.8, fs=7.6, bold_first=True):
    box = patches.FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle="round,pad=0.01,rounding_size=0.015",
        facecolor=fc, edgecolor=ec, linewidth=lw,
    )
    ax.add_patch(box)
    lines = text.split("\n")
    if bold_first and len(lines) > 1:
        ax.text(cx, cy + h * 0.16, lines[0], ha="center", va="center", fontsize=fs + 0.3, fontweight="bold", color="#111111")
        ax.text(cx, cy - h * 0.15, "\n".join(lines[1:]), ha="center", va="center", fontsize=fs - 0.3, color="#222222")
    else:
        ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold_first else "normal", color="#111111")


def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.4", lw=0.8, color="#333333"))


def main():
    apply_journal_style()
    df_raw = pd.read_parquet(E00F_PARQUET, columns=["subject_id", "exclude_time_axis", "DIAGNOSIS", "visit_month"])
    n_raw = len(df_raw)
    n_subj = df_raw["subject_id"].nunique()
    df_f = df_raw[(df_raw["exclude_time_axis"] == 0) & df_raw["DIAGNOSIS"].notna()]
    n_filt = len(df_f)
    n_excl = n_raw - n_filt
    n_pairs = int(df_f[df_f["visit_month"].notna()].sort_values(["subject_id", "visit_month"]).groupby("subject_id")["visit_month"].diff().dropna().shape[0])

    sm = pd.read_csv(PRIVATE_DIR / "split_manifest.csv")
    tr_m = sm[sm["partition"] == "train"]
    va_m = sm[sm["partition"] == "val"]
    te_m = sm[sm["partition"] == "test"]

    ph = pd.read_csv(E09_RESULTS / "phase_split_accounting.csv")
    dev_tr = ph[ph["subsplit"] == "dev_train"]
    dev_va = ph[ph["subsplit"] == "dev_val"]
    conf_p = ph[ph["phase_group"] == "Confirmation"]
    miss_p = ph[ph["phase_group"] == "Excluded_Missing_ORIGPROT"]

    assert n_raw == 22168 and n_subj == 3034 and n_filt == 21055 and n_pairs == 18009

    fig, ax = plt.subplots(figsize=(W_DOUBLE_IN, 4.9), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Top flow
    draw_box(ax, 0.50, 0.91, 0.44, 0.10,
             f"Curated Multi-Table ADNI Dataset\n{n_raw:,} raw rows across {n_subj:,} participants", fc="#EDF3F8", ec=COL_CN)
    arrow(ax, 0.50, 0.855, 0.50, 0.785)
    draw_box(ax, 0.50, 0.72, 0.52, 0.11,
             f"Leakage & Time-Axis Filtering\nMonth-0 collapse, <=180d backward MRI, 16-field blacklist (-{n_excl:,} excluded)\n"
             f"N = {n_filt:,} consultations ({n_subj:,} participants; {n_pairs:,} valid consecutive pairs)", fc="#F5F5F5")

    # Split headers
    arrow(ax, 0.34, 0.665, 0.25, 0.585)
    arrow(ax, 0.66, 0.665, 0.75, 0.585)

    draw_box(ax, 0.25, 0.53, 0.43, 0.09,
             "Branch a: Main Random Subject Split (70 / 15 / 15)\nStratified by baseline DX & ever-converted (0 overlap)", fc="#E8F4FA", ec=COL_CN)
    draw_box(ax, 0.75, 0.53, 0.45, 0.09,
             "Branch b: E09 Enrollment-Cohort Holdout\nDefined by ORIGPROT (rollovers remain in Dev; 0 overlap)", fc="#FFF3E6", ec=COL_AD)

    # Branch A children
    arrow(ax, 0.14, 0.48, 0.10, 0.40)
    arrow(ax, 0.25, 0.48, 0.25, 0.40)
    arrow(ax, 0.36, 0.48, 0.40, 0.40)

    draw_box(ax, 0.095, 0.31, 0.145, 0.15,
             f"Train\n{len(tr_m):,} subj\n{tr_m['time_axis_visits'].sum():,} visits\n({tr_m['raw_visits'].sum():,} raw)", fc="#FFFFFF", ec=COL_CN, fs=7.0)
    draw_box(ax, 0.250, 0.31, 0.145, 0.15,
             f"Validation\n{len(va_m):,} subj\n{va_m['time_axis_visits'].sum():,} visits\n(Temp / Quantiles)", fc="#FFFFFF", ec=COL_TEAL, fs=7.0)
    draw_box(ax, 0.405, 0.31, 0.145, 0.15,
             f"Held-Out Test\n{len(te_m):,} subj\n{te_m['time_axis_visits'].sum():,} visits\n(Final Reporting)", fc="#FFFFFF", ec=COL_AD, fs=7.0)

    # Branch B children
    arrow(ax, 0.62, 0.48, 0.60, 0.40)
    arrow(ax, 0.77, 0.48, 0.77, 0.40)
    arrow(ax, 0.88, 0.48, 0.91, 0.40)

    draw_box(ax, 0.595, 0.31, 0.165, 0.15,
             f"Dev (ADNI1 / GO)\n{int(dev_tr['n_participants'].sum()+dev_va['n_participants'].sum()):,} subj\n"
             f"{int(dev_tr['n_filtered_consultations'].sum()+dev_va['n_filtered_consultations'].sum()):,} visits\n(85/15: {int(dev_tr['n_participants'].sum())}/{int(dev_va['n_participants'].sum())})",
             fc="#FFFFFF", ec=COL_CN, fs=6.9)
    draw_box(ax, 0.768, 0.31, 0.155, 0.15,
             f"Conf (ADNI2 / 3)\n{int(conf_p['n_participants'].sum()):,} subj\n{int(conf_p['n_filtered_consultations'].sum()):,} visits\n(759 / 681 subj)",
             fc="#FFFFFF", ec=COL_AD, fs=6.9)
    draw_box(ax, 0.922, 0.31, 0.130, 0.15,
             f"Excluded\nMissing ORIGPROT:\n{int(miss_p['n_participants'].sum())} subj ({int(miss_p['n_filtered_consultations'].sum()):,} vis)\nADNI4: 0 subj",
             fc="#F2F2F2", ec=COL_MUTED, fs=6.6)

    # Footer panels a / b labels
    ax.text(0.02, 0.60, "a", fontsize=10.5, fontweight="bold")
    ax.text(0.51, 0.60, "b", fontsize=10.5, fontweight="bold")

    ax.text(0.50, 0.12,
            "Note: All models enforce subject-level partitioning, zero imputation, and backward-only MRI alignment (<=180 days).\n"
            "E09 Confirmation evaluates single-shot transport across ADNI enrollment protocols rather than pure calendar time.",
            ha="center", va="center", fontsize=7.5, color="#444444",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#FAFAFA", edgecolor="#CCCCCC", lw=0.5))

    cap = (
        r"\textbf{Fig. 2} Cohort assembly and dual participant-grouped partitioning workflows across "
        r"$22{,}168$ raw records curated into $N = 21{,}055$ time-axis consultations ($3{,}034$ participants; "
        r"$18{,}009$ valid consecutive visit pairs): \textbf{a} main stratified 70/15/15 train, validation, and held-out test split; "
        r"\textbf{b} enrollment-cohort phase split contrasting ADNI1/ADNIGO development ($913$ participants, $85/15$ split) "
        r"against single-shot ADNI2/ADNI3 confirmation ($1{,}440$ participants) with excluded unmerged participants ($681$ lacking ORIGPROT; $0$ ADNI4)"
    )
    save_pub_fig(fig, OUT_DIR, "Fig2", cap)


if __name__ == "__main__":
    main()
