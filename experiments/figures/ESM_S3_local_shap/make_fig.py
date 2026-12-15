"""
Supplementary Fig. S3: Local TreeSHAP waterfall decompositions for two anonymized representative
held-out test profiles (a: MCI profile with discordant CSF/MRI; b: overt AD profile). Zero subject IDs!
"""
from __future__ import annotations
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _fig_style import (
    apply_journal_style, W_DOUBLE_IN, save_pub_fig, panel_label,
    load_e00f_ssot, E00F_PARQUET, PRIVATE_DIR, COL_CN, COL_AD,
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

    clf = CatBoostClassifier()
    clf.load_model(str(PRIVATE_DIR / "e00f_weights/stager_tier_specific_T4_e00f.cbm"))
    f_names = list(clf.feature_names_)
    X_te = df_te[f_names].astype(float)
    probs = softmax(clf.predict(X_te, prediction_type="RawFormulaVal"), T4_val)
    sv = clf.get_feature_importance(data=Pool(X_te), type="ShapValues")  # (N, 3, F+1)

    # Pick first complete T4 test row with true MCI & borderline AD prob ~0.35-0.55, and first true AD row with P(AD)>0.90
    comp = (df_te["ABETA"].notna() & (df_te["mri_obs"] == 1) & df_te["MMSE"].notna() & df_te["CDGLOBAL"].notna()).values
    mci_cands = np.where(comp & (df_te["DX_label"].values == 1) & (probs[:, 2] >= 0.25) & (probs[:, 2] <= 0.60))[0]
    ad_cands = np.where(comp & (df_te["DX_label"].values == 2) & (probs[:, 2] >= 0.85))[0]
    idx_mci = int(mci_cands[0])
    idx_ad = int(ad_cands[0])

    fig, axes = plt.subplots(1, 2, figsize=(W_DOUBLE_IN, 3.6), dpi=300)
    plt.subplots_adjust(left=0.18, right=0.97, top=0.86, bottom=0.16, wspace=0.52)

    for ax, idx, ltr, title_str in [
        (axes[0], idx_mci, "a", f"Representative Borderline MCI Profile (P(AD)={probs[idx_mci,2]:.2f})"),
        (axes[1], idx_ad, "b", f"Representative Overt AD Profile (P(AD)={probs[idx_ad,2]:.2f})"),
    ]:
        phi = sv[idx, 2, :-1]  # AD-class log-odds SHAP
        top_k = np.argsort(np.abs(phi))[::-1][:10][::-1]
        vals = phi[top_k]
        ys = np.arange(len(top_k))
        cols = [COL_AD if v > 0 else COL_CN for v in vals]
        ax.barh(ys, vals, height=0.62, color=cols, edgecolor="#222222", lw=0.5)
        ax.axvline(0.0, color="#222222", ls="--", lw=0.7)
        lbls = []
        for k in top_k:
            fn = f_names[k]
            rv = X_te.iloc[idx, k]
            lbls.append(f"{fn[:16]}={rv:.2f}" if abs(rv) < 100 else f"{fn[:16]}={rv:.0f}")
        ax.set_yticks(ys)
        ax.set_yticklabels(lbls, fontsize=6.6)
        ax.set_xlabel("AD log-odds contribution (TreeSHAP)")
        ax.text(0.0, 1.02, title_str, transform=ax.transAxes, fontsize=7.5, fontweight="bold")
        panel_label(ax, ltr, x=-0.42)

    cap = (
        r"\textbf{Fig. S3} Anonymized local TreeSHAP AD-class log-odds decompositions from the tier-specific T4 stager "
        r"on complete multimodal held-out test profiles: \textbf{a} borderline MCI encounter showing opposing cognitive vs.\ biomarker pushes; "
        r"\textbf{b} overt AD encounter driven concordantly by impaired CDR/MMSE/FAQ and atrophy/biomarker markers"
    )
    save_pub_fig(fig, OUT_DIR, "FigS3", cap)


if __name__ == "__main__":
    main()
