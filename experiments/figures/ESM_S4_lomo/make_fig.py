"""
Supplementary Fig. S4: Leave-one-modality-out (LOMO) Delta P(AD) distribution across ALL
complete-multimodal MCI and AD held-out test consultations (E00f T4 model).
"""
from __future__ import annotations
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _fig_style import (
    apply_journal_style, W_SINGLE_IN, save_pub_fig,
    load_e00f_ssot, E00F_PARQUET, PRIVATE_DIR, COL_CN, COL_MCI, COL_AD, COL_TEAL,
)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from common.loaders import get_time_axis_df, load_and_verify_splits, load_config
from common.metrics import softmax

OUT_DIR = Path(__file__).resolve().parent


def main():
    apply_journal_style()
    ssot = load_e00f_ssot()
    T4_val = float([r for r in ssot["model_a_tier_specific_test"] if r["tier"] == "T4"][0]["val_temperature"])

    cfg = load_config()
    splits, _ = load_and_verify_splits(cfg)
    df_raw = pd.read_parquet(E00F_PARQUET)
    if "MMSCORE" in df_raw.columns:
        df_raw["MMSE"] = df_raw["MMSCORE"].fillna(df_raw["MMSE"])
        df_raw = df_raw.drop(columns=["MMSCORE"])
    df_te = get_time_axis_df(df_raw)
    df_te = df_te[df_te["subject_id"].isin(splits["test"])].copy().reset_index(drop=True)

    # All complete-T4 MCI and AD visits
    sub = df_te[(df_te["DX_label"].isin([1, 2])) & df_te["ABETA"].notna() & (df_te["mri_obs"] == 1) & df_te["MMSE"].notna() & df_te["CDGLOBAL"].notna()].copy().reset_index(drop=True)
    clf = CatBoostClassifier()
    clf.load_model(str(PRIVATE_DIR / "e00f_weights/stager_tier_specific_T4_e00f.cbm"))
    f_names = list(clf.feature_names_)
    X_base = sub[f_names].astype(float)
    p_base = softmax(clf.predict(X_base, prediction_type="RawFormulaVal"), T4_val)[:, 2]

    blocks = [
        ("Withhold CDR", [c for c in f_names if c in {"CDGLOBAL", "CDRSB"}]),
        ("Withhold MMSE", ["MMSE"]),
        ("Withhold Other Cog", [c for c in f_names if c in {"FAQTOTAL", "TOTSCORE", "MOCA"}]),
        ("Withhold MRI", [c for c in f_names if ("norm" in c or "combat" in c or "asymmetry" in c or "mri_" in c)]),
        ("Withhold CSF", [c for c in f_names if ("ABETA" in c or "TAU" in c)]),
        ("Withhold APOE4", ["apoe4_count"]),
    ]

    deltas = []
    lbls = []
    for bl, cols in blocks:
        Xm = X_base.copy()
        for c in cols:
            if c in Xm.columns:
                Xm[c] = np.nan
        pm = softmax(clf.predict(Xm, prediction_type="RawFormulaVal"), T4_val)[:, 2]
        deltas.append(pm - p_base)
        lbls.append(bl)

    fig, ax = plt.subplots(figsize=(W_SINGLE_IN * 1.45, 3.2), dpi=300)
    plt.subplots_adjust(left=0.24, right=0.96, top=0.90, bottom=0.17)
    bp = ax.boxplot(deltas[::-1], vert=False, positions=np.arange(len(blocks)), widths=0.58, patch_artist=True, showfliers=False,
                    medianprops={"color": "black", "lw": 1.3})
    for patch in bp["boxes"]:
        patch.set_facecolor(COL_CN)
        patch.set_alpha(0.75)
    ax.axvline(0.0, color=COL_AD, ls="--", lw=0.8)
    ax.set_yticks(np.arange(len(blocks)))
    ax.set_yticklabels(lbls[::-1], fontsize=7.5)
    ax.set_xlabel("Change in predicted AD probability, P(AD | masked) - P(AD | full)")
    ax.text(0.98, 0.04, f"N = {len(sub)} MCI/AD visits\n({sub['subject_id'].nunique()} subj; T4 complete)",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6.6,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#CCCCCC", lw=0.5))

    cap = (
        rf"\textbf{{Fig. S4}} Leave-one-modality-out inference sensitivity ($\Delta P(\mathrm{{AD}}) = P(\mathrm{{AD}} \mid \text{{masked}}) - P(\mathrm{{AD}} \mid \text{{full}})$) "
        rf"across all $N = {len(sub)}$ complete-T4 MCI and AD held-out test consultations (${sub['subject_id'].nunique()}$ participants), illustrating how masking "
        r"individual modality blocks shifts posterior AD risk probabilities relative to complete intake"
    )
    save_pub_fig(fig, OUT_DIR, "FigS4", cap)


if __name__ == "__main__":
    main()
