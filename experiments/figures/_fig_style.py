"""
Shared NetMAHIB / Springer Nature publication styling & strict numbers-verification helpers.
"""
from __future__ import annotations
import json
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

FIGURES_ROOT = Path(__file__).resolve().parent
EXP_DIR = FIGURES_ROOT.parent
ROOT_DIR = EXP_DIR.parent
E00F_DIR = EXP_DIR / "06_paper_tables_and_audit"
E00F_PARQUET = E00F_DIR / "data" / "unified_visits_final.parquet"
E00F_JSON = E00F_DIR / "results" / "numbers_final.json"
E00F_RESULTS = E00F_DIR / "results"
E09_RESULTS = EXP_DIR / "07_phase_evaluation" / "results"
ENET_RESULTS = EXP_DIR / "08_network_analysis" / "results"
PRIVATE_DIR = EXP_DIR / "cached_predictions"

W_SINGLE_IN = 84.0 / 25.4
W_DOUBLE_IN = 174.0 / 25.4

# Okabe-Ito colour-blind-safe palette (contrast >= 4.5:1 on white)
COL_CN = "#0072B2"     # Blue
COL_MCI = "#E69F00"    # Orange / Amber (darken text if drawn on white)
COL_MCI_TEXT = "#9E5E00"
COL_AD = "#D55E00"     # Vermilion
COL_TEAL = "#009E73"   # Bluish green
COL_PURPLE = "#CC79A7" # Reddish purple
COL_SKY = "#56B4E9"    # Sky blue
COL_DARK = "#222222"   # Charcoal
COL_MUTED = "#666666"  # Neutral grey

DX_COLORS = {"CN": COL_CN, "MCI": COL_MCI, "AD": COL_AD}
DX_HATCHES = {"CN": "", "MCI": "//", "AD": "xx"}
DX_MARKERS = {"CN": "o", "MCI": "s", "AD": "^"}


def apply_journal_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.5,
        "axes.labelsize": 9.0,
        "axes.titlesize": 9.0,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "lines.linewidth": 1.0,
        "patch.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def panel_label(ax, letter: str, x: float = -0.14, y: float = 1.06):
    ax.text(
        x, y, letter, transform=ax.transAxes,
        fontsize=10.5, fontweight="bold", va="bottom", ha="left", color="#000000",
    )


def save_pub_fig(fig: plt.Figure, out_dir: Path, stem: str, caption_tex: str | None = None):
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    if caption_tex is not None:
        (out_dir / "caption.tex").write_text(caption_tex.strip() + "\n", encoding="utf-8")
    print(f"  [SAVED] {pdf_path.name} & {png_path.name} -> {out_dir.name}")


def load_e00f_ssot() -> dict:
    with open(E00F_JSON, "r", encoding="utf-8") as f:
        return json.load(f)


def assert_close_ssot(name: str, observed: float, expected: float, tol: float = 1e-3):
    assert abs(float(observed) - float(expected)) <= tol, (
        f"SSOT VERIFICATION FAILED for {name}: plotted={observed}, numbers_final={expected}, tol={tol}"
    )
