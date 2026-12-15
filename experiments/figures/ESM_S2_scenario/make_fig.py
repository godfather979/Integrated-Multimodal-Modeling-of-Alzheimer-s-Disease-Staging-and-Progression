"""
Supplementary Fig. S2: Scenario Lab hypothetical sensitivity trajectories (labeled non-causal, literature priors).
Demonstrates bounded M_life in [0.85, 1.35] applied to baseline Model B MCI MMSE decline curve (illustrative profile).
"""
from __future__ import annotations
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _fig_style import (
    apply_journal_style, W_SINGLE_IN, save_pub_fig,
    E00F_PARQUET, PRIVATE_DIR, COL_CN, COL_MCI, COL_AD, COL_TEAL,
)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from common.loaders import get_time_axis_df, import_twin_constants, load_and_verify_splits, load_config
from 01_cohort_freeze.run import build_anchors_with_history
from 06_paper_tables_and_audit.run_all import build_final_feature_tiers

OUT_DIR = Path(__file__).resolve().parent


def main():
    apply_journal_style()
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
    df_te = get_time_axis_df(df_raw)
    df_te = df_te[df_te["subject_id"].isin(splits["test"])].copy()

    # Construct synthetic median MCI anchor profile cleanly from test MCI medians (no specific subject!)
    mci_vis = df_te[df_te["DIAGNOSIS"] == 2]
    synth = {f"feat_{c}": float(mci_vis[c].median()) for c in t2b_cols}
    X_syn = pd.DataFrame([synth])[feat_cols].astype(float)
    mmse0 = synth["feat_MMSE"]

    deltas = {0: 0.0}
    for h in [6, 12, 24]:
        reg = CatBoostRegressor()
        reg.load_model(str(PRIVATE_DIR / f"e00f_weights/progression_gbm_MMSE_{h}m_e00f.cbm"))
        pred_val = float(reg.predict(X_syn)[0])
        deltas[h] = pred_val - mmse0

    horizons = np.array([0, 6, 12, 24], dtype=float)
    base_d = np.array([deltas[h] for h in [0, 6, 12, 24]], dtype=float)

    fig, ax = plt.subplots(figsize=(W_SINGLE_IN * 1.35, 3.1), dpi=300)
    plt.subplots_adjust(left=0.15, right=0.96, top=0.88, bottom=0.18)

    y_low = np.clip(mmse0 + 0.85 * base_d, 0, 30)
    y_base = np.clip(mmse0 + 1.00 * base_d, 0, 30)
    y_high = np.clip(mmse0 + 1.35 * base_d, 0, 30)

    ax.fill_between(horizons, y_high, y_low, color=COL_CN, alpha=0.14, label="Bounded literature prior [0.85x, 1.35x]")
    ax.plot(horizons, y_low, "--", color=COL_TEAL, lw=1.2, marker="^", ms=4.2, label="Lower risk multiplier (0.85x, hypothetical)")
    ax.plot(horizons, y_base, "-", color=COL_CN, lw=1.4, marker="o", ms=4.5, label=f"Unmodified Model B (median MCI, MMSE={mmse0:.1f})")
    ax.plot(horizons, y_high, "-.", color=COL_AD, lw=1.2, marker="s", ms=4.2, label="Elevated risk multiplier (1.35x, hypothetical)")

    ax.text(0.03, 0.05, "HYPOTHETICAL NON-CAUSAL SENSITIVITY\nPriors taken from literature, not learned in ADNI",
            transform=ax.transAxes, fontsize=6.2, fontweight="bold", color=COL_AD,
            bbox=dict(boxstyle="round,pad=0.2", fc="#FFF5F2", ec=COL_AD, lw=0.5))

    ax.set_xticks([0, 6, 12, 24])
    ax.set_xlabel("Forecast horizon (months)")
    ax.set_ylabel("Projected MMSE (0--30)")
    ax.set_ylim(min(y_high) - 0.8, mmse0 + 0.6)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 0.18), fontsize=6.0)

    cap = (
        r"\textbf{Fig. S2} Exploratory non-causal Scenario Lab sensitivity envelopes (hypothetical illustration, not learned from ADNI): "
        r"clamped literature-prior multipliers ($M_{\mathrm{life}} \in [0.85, 1.35]$) applied to predicted Model~B MMSE changes "
        r"from a median held-out MCI clinical profile ($\mathrm{MMSE}_0 = 28.0$) across 6-, 12-, and 24-month horizons"
    )
    save_pub_fig(fig, OUT_DIR, "FigS2", cap)


if __name__ == "__main__":
    main()
