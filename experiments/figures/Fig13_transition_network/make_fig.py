"""
Fig. 13: N1 Diagnostic state-transition network (18,009 consecutive pairs, 2,944 subjects).
a) Directed transition graph (edge width ~ prob, node size ~ stationary mass pi)
b) Heatmap comparing empirical row-normalized P and CTMC 12-month-equivalent P_12m
c) Expected months to first AD from CN and MCI by APOE e4 status (reversions allowed vs disabled)
"""
from __future__ import annotations
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _fig_style import (
    apply_journal_style, W_DOUBLE_IN, save_pub_fig, panel_label,
    ENET_RESULTS, COL_CN, COL_MCI, COL_AD, COL_TEAL,
)

OUT_DIR = Path(__file__).resolve().parent


def parse_ci(s: str):
    parts = s.strip("[]").split(",")
    return float(parts[0]), float(parts[1])


def main():
    apply_journal_style()
    tmat = pd.read_csv(ENET_RESULTS / "n1_transition_matrices.csv")
    summ = pd.read_csv(ENET_RESULTS / "n1_summary_metrics.csv").set_index("stratum")

    ov = tmat[tmat["stratum"] == "Overall"]
    states = ["CN", "MCI", "AD"]
    P_emp = np.zeros((3, 3))
    P_12m = np.zeros((3, 3))
    ci_txt = np.empty((3, 3), dtype=object)
    for _, r in ov.iterrows():
        i, j = states.index(r["from_state"]), states.index(r["to_state"])
        P_emp[i, j] = r["row_prob"]
        P_12m[i, j] = r["p12m_prob"]
        ci_txt[i, j] = f"{r['row_prob']*100:.1f}%\n({r['p12m_prob']*100:.1f}%)"

    pi_ov = [float(summ.loc["Overall", f"pi_{s}"]) for s in states]

    fig, axes = plt.subplots(1, 3, figsize=(W_DOUBLE_IN, 3.25), dpi=300, gridspec_kw={"width_ratios": [1.05, 1.0, 1.1]})
    plt.subplots_adjust(left=0.05, right=0.985, top=0.87, bottom=0.19, wspace=0.35)

    # Panel a: Directed Markov graph
    ax = axes[0]
    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(-1.1, 1.35)
    ax.axis("off")
    pos = {"CN": (-0.85, 0.72), "MCI": (0.85, 0.72), "AD": (0.0, -0.62)}
    cols = {"CN": COL_CN, "MCI": COL_MCI, "AD": COL_AD}

    # Draw edges between distinct nodes cleanly
    for i, fi in enumerate(states):
        for j, tj in enumerate(states):
            p = P_emp[i, j]
            x1, y1 = pos[fi]
            x2, y2 = pos[tj]
            if i == j:
                # Self-loop annotation near node
                ox = -0.35 if fi == "CN" else (0.35 if fi == "MCI" else 0.0)
                oy = 0.42 if fi != "AD" else -0.40
                ax.text(x1 + ox, y1 + oy, f"Stay\n{p*100:.1f}%", ha="center", va="center", fontsize=6.6,
                        color="#111111", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=cols[fi], lw=0.6))
                continue
            is_rev = i > j
            ls = "--" if is_rev else "-"
            lw = max(0.5, p * 22.0)
            rad = 0.22 if is_rev else 0.14
            ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                        arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.35",
                                        lw=lw, ls=ls, color="#111111" if not is_rev else "#666666",
                                        shrinkA=18, shrinkB=18, connectionstyle=f"arc3,rad={rad}"))
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            nx_dir, ny_dir = -(y2 - y1), (x2 - x1)
            norm = max((nx_dir**2 + ny_dir**2)**0.5, 1e-6)
            off = -0.22 if not is_rev else 0.20
            if {fi, tj} == {"CN", "MCI"}:
                off = -0.25 if not is_rev else 0.23
            ax.text(mx + off * nx_dir / norm, my + off * ny_dir / norm, f"{p*100:.1f}%",
                    ha="center", va="center", fontsize=6.5, fontweight="bold" if not is_rev else "normal",
                    color="#111111" if not is_rev else "#555555")

    for s, pi_v in zip(states, pi_ov):
        x, y = pos[s]
        ax.scatter(x, y, s=380 + pi_v * 1400, color=cols[s], edgecolors="#111111", linewidth=1.0, zorder=5)
        ax.text(x, y, f"{s}\n$\\pi$={pi_v:.2f}", ha="center", va="center", fontsize=7.0, fontweight="bold", color="white", zorder=6)
    panel_label(ax, "a", x=-0.05, y=1.06)

    # Panel b: Transition probability heatmap (Empirical top line, 12m CTMC in parentheses)
    ax = axes[1]
    ax.imshow(P_emp, cmap="YlGnBu", vmin=0.0, vmax=1.0)
    for i in range(3):
        for j in range(3):
            v = P_emp[i, j]
            ax.text(j, i, ci_txt[i, j], ha="center", va="center", fontsize=6.8,
                    color="white" if v > 0.55 else "#111111", fontweight="bold" if i == j else "normal")
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(states)
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(states)
    ax.set_xlabel("Next visit state (12m CTMC in parens)")
    ax.set_ylabel("Current visit state")
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)
    panel_label(ax, "b", x=-0.22, y=1.06)

    # Panel c: Expected months to first AD by APOE e4 status (reversions allowed vs disabled)
    ax = axes[2]
    st_keys = ["APOE_e4_noncarrier (e4=0, genotyped)", "APOE_e4_carrier (e4>=1, genotyped)"]
    labels_c = ["CN->AD\n(rev allow)", "CN->AD\n(no rev)", "MCI->AD\n(rev allow)", "MCI->AD\n(no rev)"]
    cols_spec = [
        ("months_to_AD_from_CN_rev_allowed", "months_to_AD_from_CN_rev_ci"),
        ("months_to_AD_from_CN_no_rev", "months_to_AD_from_CN_no_rev_ci"),
        ("months_to_AD_from_MCI_rev_allowed", "months_to_AD_from_MCI_rev_ci"),
        ("months_to_AD_from_MCI_no_rev", "months_to_AD_from_MCI_no_rev_ci"),
    ]
    xc = np.arange(4)
    w = 0.36
    for si, (sk, slbl, col, ht) in enumerate([
        (st_keys[0], "APOE e4- (0 alleles)", COL_CN, ""),
        (st_keys[1], "APOE e4+ (>=1 allele)", COL_AD, "//"),
    ]):
        row = summ.loc[sk]
        vals, elo, ehi = [], [], []
        for vc, cc in cols_spec:
            v = float(row[vc])
            lo, hi = parse_ci(row[cc])
            vals.append(v)
            elo.append(v - lo)
            ehi.append(hi - v)
        ax.bar(xc + (si - 0.5) * w, vals, width=w, color=col, edgecolor="#222222", lw=0.6, hatch=ht,
               yerr=[elo, ehi], error_kw={"ecolor": "#111111", "lw": 0.7, "capsize": 2.0}, label=slbl)

    ax.set_xticks(xc)
    ax.set_xticklabels(labels_c, fontsize=6.4)
    ax.set_ylabel("Expected months to first AD")
    ax.set_ylim(0, 520)
    ax.legend(frameon=False, loc="upper right", fontsize=6.6)
    panel_label(ax, "c", x=-0.18, y=1.06)

    cap = (
        r"\textbf{Fig. 13} Diagnostic state-transition network across all $N = 18{,}009$ consecutive consultation pairs "
        r"($2{,}944$ participants; descriptive Markov formulation): "
        r"\textbf{a} directed empirical state-transition graph (solid forward progression arcs, dashed reversion arcs, node areas proportional to stationary distribution $\pi$); "
        r"\textbf{b} row-normalized empirical transition probabilities alongside continuous-time 12-month-equivalent CTMC probabilities (in parentheses); "
        r"\textbf{c} expected months to first AD transition from CN and MCI stratified by corrected APOE $\varepsilon4$ carrier status with reversions allowed vs.\ disabled (95\% cluster CIs)"
    )
    save_pub_fig(fig, OUT_DIR, "Fig13", cap)


if __name__ == "__main__":
    main()
