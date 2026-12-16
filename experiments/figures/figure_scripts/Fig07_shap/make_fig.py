"""
Fig. 7: TreeSHAP explainability on held-out ADNI test consultations (N = 3,022).
a) Mean |SHAP| share grouped by clinical modality (comparing T4 staging vs T1 sparse vs 12m Conversion)
b) Beeswarm summary of AD-class SHAP contributions across the top 15 T4 predictors (normalized feature rank color)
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
    load_e00f_ssot, assert_close_ssot, E00F_PARQUET, E00F_RESULTS, PRIVATE_DIR,
    COL_CN, COL_MCI, COL_AD, COL_TEAL, COL_PURPLE, COL_SKY, COL_DARK,
)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from _common.loaders import get_time_axis_df, load_and_verify_splits, load_config

OUT_DIR = Path(__file__).resolve().parent


def main():
    apply_journal_style()
    ssot = load_e00f_ssot()
    shap_df = pd.read_csv(E00F_RESULTS / "treeshap_modality_comparison_e00e_vs_e00f.csv")

    # Verify vs ssot
    t4_sh = shap_df[shap_df["model"] == "TierSpecific_T4"].set_index("modality")
    ssot_t4 = {r["modality"]: r["e00f_share_pct"] for r in ssot["treeshap_modality_comparison"] if r["model"] == "TierSpecific_T4"}
    for m, val in ssot_t4.items():
        assert_close_ssot(f"Fig7_SHAP_{m}", t4_sh.loc[m, "e00f_share_pct"], val, 1e-2)

    # Compute exact TreeSHAP values for T4 on held-out test set (N=3,022)
    cfg = load_config()
    splits, _ = load_and_verify_splits(cfg)
    df_raw = pd.read_parquet(E00F_PARQUET)
    if "MMSCORE" in df_raw.columns:
        df_raw["MMSE"] = df_raw["MMSCORE"].fillna(df_raw["MMSE"])
        df_raw = df_raw.drop(columns=["MMSCORE"])
    df_te = get_time_axis_df(df_raw)
    df_te = df_te[df_te["subject_id"].isin(splits["test"])].copy().reset_index(drop=True)
    assert len(df_te) == 3022

    clf_t4 = CatBoostClassifier()
    clf_t4.load_model(str(PRIVATE_DIR / "e00f_weights/stager_tier_specific_T4_e00f.cbm"))
    f_names = list(clf_t4.feature_names_)
    X_te = df_te[f_names].astype(float)
    sv = clf_t4.get_feature_importance(data=Pool(X_te), type="ShapValues")  # (N, 3, F+1)
    # AD class log-odds contributions (class index 2) for directional beeswarm, sorted by 3-class mean |SHAP|
    mean_abs_all = np.mean(np.abs(sv[:, :, :-1]), axis=(0, 1))
    top_idx = np.argsort(mean_abs_all)[::-1][:14]
    ad_shap = sv[:, 2, :-1]  # (N, F)

    # Plot 1x2 174mm
    fig, axes = plt.subplots(1, 2, figsize=(W_DOUBLE_IN, 3.8), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.35]})
    plt.subplots_adjust(left=0.14, right=0.96, top=0.88, bottom=0.15, wspace=0.52)

    # Panel a: Horizontal stacked / grouped modality share for TierSpecific_T4, TierSpecific_T1, Conv_AD_only_MCI_12m
    ax = axes[0]
    mods_order = ["CDR", "MMSE", "Other_Neuropsych", "FreeSurfer_MRI", "APOE4", "Demographics", "CSF_Biomarkers"]
    mod_lbls = {
        "CDR": "CDR (Global/SB)", "MMSE": "MMSE", "Other_Neuropsych": "FAQ/ADAS11/MoCA",
        "FreeSurfer_MRI": "Structural MRI", "APOE4": "APOE genotype",
        "Demographics": "Age/Sex/Edu", "CSF_Biomarkers": "CSF markers",
    }
    t4_shares = [float(t4_sh.loc[m, "e00f_share_pct"]) if m in t4_sh.index else 0.0 for m in mods_order]
    conv_sh = shap_df[shap_df["model"] == "Conv_AD_only_MCI_12m"].set_index("modality")
    cv_shares = [float(conv_sh.loc[m, "e00f_share_pct"]) if m in conv_sh.index else 0.0 for m in mods_order]

    y = np.arange(len(mods_order))[::-1]
    h = 0.36
    ax.barh(y + h / 2, t4_shares, height=h, color=COL_CN, edgecolor="#222222", lw=0.5, label="Staging T4 (N=3,022)")
    ax.barh(y - h / 2, cv_shares, height=h, color=COL_AD, edgecolor="#222222", lw=0.5, hatch="//", label="Conv 12m MCI (N=707)")
    for yi, v1, v2 in zip(y, t4_shares, cv_shares):
        ax.text(v1 + 0.8, yi + h / 2, f"{v1:.1f}%", va="center", ha="left", fontsize=6.6)
        ax.text(v2 + 0.8, yi - h / 2, f"{v2:.1f}%", va="center", ha="left", fontsize=6.6)
    ax.set_yticks(y)
    ax.set_yticklabels([mod_lbls[m] for m in mods_order], fontsize=7.3)
    ax.set_xlabel("Share of mean |TreeSHAP| (%)")
    ax.set_xlim(0, 58)
    ax.legend(frameon=False, loc="lower right", fontsize=6.8)
    panel_label(ax, "a", x=-0.42)

    # Panel b: Beeswarm of top 14 T4 predictors for AD class log-odds (subsampled 600 stratified points for clean vector PDF!)
    ax = axes[1]
    rng = np.random.default_rng(42)
    sub_idx = rng.choice(len(X_te), size=min(600, len(X_te)), replace=False)
    nice_name = {
        "CDGLOBAL": "CDR Global", "MMSE": "MMSE", "CDRSB": "CDR-SB", "FAQTOTAL": "FAQ",
        "TOTSCORE": "ADAS-Cog 11", "apoe4_count": "APOE4 count", "entry_age": "Entry age",
        "MOCA": "MoCA", "whole_brain_norm": "Whole-brain/ICV", "hippo_combined_norm": "Hippoc./ICV",
        "Left.Amygdala_norm": "L. Amygdala/ICV", "Right.Amygdala_norm": "R. Amygdala/ICV",
        "rh_middletemporal_thickness_combat": "R. MidTemp thick.", "mri_gap_months": "MRI lag (mo)",
        "lh_entorhinal_thickness_combat": "L. Entorhinal thick.", "education_years": "Education (yr)",
        "PTAU": "CSF p-tau", "ABETA_censored": "ABETA censored", "sex": "Sex",
    }
    cmap = plt.cm.cividis
    for rank, fi in enumerate(top_idx[::-1]):
        vals_x = ad_shap[sub_idx, fi]
        raw_v = X_te.iloc[sub_idx, fi].values.astype(float)
        notna_m = ~np.isnan(raw_v)
        colors = np.zeros((len(sub_idx), 4))
        colors[:] = [0.72, 0.72, 0.72, 0.65]  # NaN = light grey
        if notna_m.sum() > 5:
            q05, q95 = np.percentile(raw_v[notna_m], [5, 95])
            scaled = np.clip((raw_v[notna_m] - q05) / max(q95 - q05, 1e-6), 0.0, 1.0)
            colors[notna_m] = cmap(scaled)
            colors[notna_m, 3] = 0.78
        jitter = rng.uniform(-0.26, 0.26, size=len(sub_idx))
        ax.scatter(vals_x, np.full(len(sub_idx), rank) + jitter, c=colors, s=5.5, linewidths=0.0, rasterized=True)

    ax.axvline(0.0, color="#333333", ls="--", lw=0.7)
    ax.set_yticks(np.arange(len(top_idx)))
    ax.set_yticklabels([nice_name.get(f_names[i], f_names[i]) for i in top_idx[::-1]], fontsize=7.0)
    ax.set_xlabel("TreeSHAP impact on AD class log-odds")
    sm_c = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    cb = fig.colorbar(sm_c, ax=ax, fraction=0.035, pad=0.02, ticks=[0, 1])
    cb.set_ticklabels(["Low", "High"])
    cb.ax.tick_params(labelsize=6.8)
    cb.set_label("Feature value (grey = missing)", fontsize=7.0)
    panel_label(ax, "b", x=-0.38)

    cap = (
        r"\textbf{Fig. 7} Global and directional TreeSHAP attributions for E00f models on held-out ADNI test consultations: "
        r"\textbf{a} share of mean absolute Shapley importance grouped by clinical modality for tier-specific T4 staging "
        r"($N = 3{,}022$) and 12-month primary MCI-to-AD conversion ($N = 707$); "
        r"\textbf{b} AD-class TreeSHAP beeswarm summary across the top 14 T4 features ($600$-visit stratified subsample; "
        r"grey indicates native \texttt{NaN} missingness)"
    )
    save_pub_fig(fig, OUT_DIR, "Fig7", cap)


if __name__ == "__main__":
    main()
