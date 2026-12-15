"""
Fig. 1 placeholder: "Fig. 1 architecture diagram to be supplied by the authors"
"""
from __future__ import annotations
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _fig_style import apply_journal_style, W_DOUBLE_IN, save_pub_fig

OUT_DIR = Path(__file__).resolve().parent


def main():
    apply_journal_style()
    fig, ax = plt.subplots(figsize=(W_DOUBLE_IN, 3.0), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    rect = patches.FancyBboxPatch(
        (0.03, 0.08), 0.94, 0.84,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        facecolor="#E6E6E6", edgecolor="#555555", linewidth=1.0,
    )
    ax.add_patch(rect)
    ax.text(
        0.5, 0.5,
        "Fig. 1 architecture diagram to be supplied by the authors",
        ha="center", va="center", fontsize=11.0, fontweight="bold", color="#222222",
    )

    cap = (
        r"\textbf{Fig. 1} Overview of the leakage-controlled, missingness-aware multimodal digital twin architecture "
        r"connecting ADNI clinical, genetic, cerebrospinal fluid, and backward-aligned structural MRI intake "
        r"through deterministic modality-tier routing (T1--T4), validation-calibrated CatBoost syndromic staging, "
        r"multi-horizon trajectory regression with stage-conditional conformal intervals, conversion risk stratification, "
        r"and downstream state-transition and feature-interaction network analyses"
    )
    save_pub_fig(fig, OUT_DIR, "Fig1", cap)


if __name__ == "__main__":
    main()
