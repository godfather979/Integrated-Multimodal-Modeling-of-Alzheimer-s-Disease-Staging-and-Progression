"""
Clean v2 figure regeneration pipeline for NetMAHIB submission.
Imports original data/loaders from experiments/ via figure_scripts/, applies the targeted
v2 rules (2.2-2.5 & 1.4), asserts layout/collision checks and exact SSOT metrics,
and exports vector PDF + EPS (fonts embedded, no transparency) for Figs. 2-13.
Fig. 1 stays unchanged (external PNG schematic without editable source).
"""
from __future__ import annotations
import importlib.util
import shutil
import sys
import warnings
from pathlib import Path

import fitz  # PyMuPDF
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from PIL import Image
from catboost import CatBoostClassifier, Pool

FS_DIR = Path(__file__).resolve().parent
ROOT_DIR = FS_DIR.parent
EXP_DIR = ROOT_DIR / "experiments"
EXP_FIGS = EXP_DIR / "figures"
EXPORT_DIR = ROOT_DIR / "v2_figures_export"
V2_FIGS = ROOT_DIR / "v2_work" / "figures"
PREVIEW_DIR = Path(r"C:\Users\Ria Talsania\.gemini\antigravity\brain\21d5cef0-37fe-41d2-8d8d-ee350aad4f39\scratch\v2_fig_previews")

sys.path.insert(0, str(EXP_FIGS))
sys.path.insert(0, str(EXP_DIR))

from _fig_style import (
    apply_journal_style, W_DOUBLE_IN, panel_label,
    load_e00f_ssot, assert_close_ssot,
    E00F_PARQUET, E00F_RESULTS, E09_RESULTS, ENET_RESULTS, PRIVATE_DIR,
    COL_CN, COL_MCI, COL_AD, COL_TEAL, COL_MUTED, COL_PURPLE,
)
from _common.loaders import get_time_axis_df, load_and_verify_splits, load_config
from _common.metrics import cluster_bootstrap_ci


def load_mod(folder: str, mod_name: str):
    path = EXP_FIGS / folder / "make_fig.py"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _tint(hex_col: str, factor: float = 0.84):
    r, g, b = to_rgb(hex_col)
    return (1.0 - (1.0 - r) * (1.0 - factor),
            1.0 - (1.0 - g) * (1.0 - factor),
            1.0 - (1.0 - b) * (1.0 - factor))


def save_both(fig: plt.Figure, stem: str, tight: bool = True, pad: float = 0.05):
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_p = EXPORT_DIR / f"{stem}.pdf"
    eps_p = EXPORT_DIR / f"{stem}.eps"
    kw = {"bbox_inches": "tight", "pad_inches": pad} if tight else {}
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        fig.savefig(pdf_p, format="pdf", **kw)
        fig.savefig(eps_p, format="eps", **kw)
        for w in rec:
            print(f"  [WARN {stem}] {w.message}")
    plt.close(fig)

    # Check PDF size in mm & render RGB + Greyscale 300-dpi PNG previews from saved PDF
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(str(pdf_p))
    page = doc[0]
    w_mm = page.rect.width * 25.4 / 72.0
    h_mm = page.rect.height * 25.4 / 72.0
    fonts = doc.get_page_fonts(0)
    pix = page.get_pixmap(dpi=220)
    rgb_p = PREVIEW_DIR / f"{stem}_rgb.png"
    gray_p = PREVIEW_DIR / f"{stem}_gray.png"
    pix.save(str(rgb_p))
    Image.open(rgb_p).convert("L").save(gray_p)
    doc.close()

    assert w_mm <= 174.5 and h_mm <= 234.5, f"{stem} exceeds 174x234 mm: {w_mm:.1f} x {h_mm:.1f} mm"
    print(f"  [OK] {stem}: {w_mm:.1f} x {h_mm:.1f} mm | fonts={len(fonts)}")
    return w_mm, h_mm


# ---------------- Fig. 2: Cohort flow (no Note box, no ORIGPROT, readable fonts) ----------------
def make_fig2():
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

    fig, ax = plt.subplots(figsize=(W_DOUBLE_IN, 4.45), dpi=300)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0.02, 0.99)
    ax.axis("off")

    def draw_box(cx, cy, w, h, text, fc="#F7F9FB", ec="#333333", lw=0.85, ls="-", fs=7.8):
        box = patches.FancyBboxPatch(
            (cx - w / 2, cy - h / 2), w, h,
            boxstyle="round,pad=0.006,rounding_size=0.014",
            facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls,
        )
        ax.add_patch(box)
        lines = text.split("\n")
        if len(lines) > 1:
            n_sub = len(lines) - 1
            y_top_off = h * (0.28 if n_sub >= 3 else 0.21)
            ax.text(cx, cy + y_top_off, lines[0], ha="center", va="center", fontsize=fs, fontweight="bold", color="#111111")
            ax.text(cx, cy - h * (0.14 if n_sub >= 3 else 0.16), "\n".join(lines[1:]), ha="center", va="center", fontsize=max(7.2, fs - 0.35), color="#222222", linespacing=1.18)
        else:
            ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, fontweight="bold", color="#111111")

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.4", lw=0.85, color="#333333"))

    draw_box(0.50, 0.90, 0.52, 0.11,
             f"Curated Multi-Table ADNI Dataset\n{n_raw:,} raw rows across {n_subj:,} participants", fc="#EDF3F8", ec=COL_CN, fs=8.0)
    arrow(0.50, 0.835, 0.50, 0.770)
    draw_box(0.50, 0.690, 0.78, 0.135,
             f"Leakage & Time-Axis Filtering\nMonth-0 collapse, <=180d backward MRI, 16-field blacklist (-{n_excl:,} excluded)\n"
             f"N = {n_filt:,} consultations ({n_subj:,} participants; {n_pairs:,} consecutive pairs)", fc="#F5F5F5", ec="#333333", fs=7.8)

    arrow(0.32, 0.612, 0.24, 0.525)
    arrow(0.68, 0.612, 0.76, 0.525)

    draw_box(0.242, 0.458, 0.48, 0.11,
             "Branch a: Main Subject Split (70 / 15 / 15)\nStratified by baseline DX & conversion (0 overlap)", fc="#E8F4FA", ec=COL_CN, ls="-", fs=7.7)
    draw_box(0.758, 0.458, 0.49, 0.11,
             "Branch b: Enrollment-Cohort Holdout\nBy enrollment protocol record (rollovers in Dev)", fc="#FFF3E6", ec=COL_AD, ls="--", fs=7.7)

    # Branch a children
    arrow(0.12, 0.392, 0.080, 0.308)
    arrow(0.242, 0.392, 0.244, 0.308)
    arrow(0.37, 0.392, 0.408, 0.308)
    draw_box(0.080, 0.180, 0.148, 0.225,
             f"Train\n{len(tr_m):,} subj\n{tr_m['time_axis_visits'].sum():,} visits\n{tr_m['raw_visits'].sum():,} raw", fc="#FFFFFF", ec=COL_CN, fs=7.5)
    draw_box(0.244, 0.180, 0.152, 0.225,
             f"Validation\n{len(va_m):,} subj\n{va_m['time_axis_visits'].sum():,} visits\nTemp / Quantiles", fc="#FFFFFF", ec=COL_TEAL, ls="-.", fs=7.5)
    draw_box(0.408, 0.180, 0.148, 0.225,
             f"Held-Out Test\n{len(te_m):,} subj\n{te_m['time_axis_visits'].sum():,} visits\nFinal reporting", fc="#FFFFFF", ec=COL_AD, ls="--", fs=7.5)

    # Branch b children
    arrow(0.62, 0.392, 0.580, 0.308)
    arrow(0.758, 0.392, 0.750, 0.308)
    arrow(0.89, 0.392, 0.922, 0.308)
    draw_box(0.580, 0.180, 0.162, 0.225,
             f"Dev (ADNI1/GO)\n{int(dev_tr['n_participants'].sum()+dev_va['n_participants'].sum()):,} subj\n"
             f"{int(dev_tr['n_filtered_consultations'].sum()+dev_va['n_filtered_consultations'].sum()):,} visits\n"
             f"85/15: {int(dev_tr['n_participants'].sum())}/{int(dev_va['n_participants'].sum())}",
             fc="#FFFFFF", ec=COL_CN, fs=7.5)
    draw_box(0.750, 0.180, 0.150, 0.225,
             f"Conf (ADNI2/3)\n{int(conf_p['n_participants'].sum()):,} subj\n"
             f"{int(conf_p['n_filtered_consultations'].sum()):,} visits\n759 / 681 subj",
             fc="#FFFFFF", ec=COL_AD, ls="--", fs=7.5)
    draw_box(0.920, 0.180, 0.162, 0.225,
             f"Excluded\nNo protocol rec.\n{int(miss_p['n_participants'].sum())} subj ({int(miss_p['n_filtered_consultations'].sum()):,} vis)\nADNI4: 0 subj",
             fc="#F2F2F2", ec=COL_MUTED, ls=":", fs=7.4)

    ax.text(0.015, 0.535, "a", fontsize=10.5, fontweight="bold")
    ax.text(0.525, 0.535, "b", fontsize=10.5, fontweight="bold")
    save_both(fig, "Fig2", tight=True, pad=0.05)


# ---------------- Fig. 3: Missingness ----------------
def make_fig3():
    m = load_mod("Fig04_missingness", "m_fig4")
    m.setup_fonts()
    data = m.compute_data()
    cfg = {
        "left_a": 0.162, "w_tot": 0.578, "gap_ab": 0.162, "gap_bc": 0.083,
        "bottom": 0.170, "height": 0.650, "xlim_a": 115.0, "xlim_b": 55.0,
        "val_fs_ab": 8.0, "ytick_fs_a": 8.0, "ytick_fs_b": 8.0, "val_fs_c": 7.5,
        "leg_fs": 8.0, "w_bar_c": 0.28, "off_c": 0.22,
        "panel_y": 0.915, "pa_x": 0.012, "pb_x": 0.0, "pc_x": 0.0,
    }
    best = None
    for _ in range(12):
        wa = cfg["w_tot"] * (1.00 / 3.05)
        wb = cfg["w_tot"] * (1.15 / 3.05)
        xa = cfg["left_a"]
        xb = xa + wa + cfg["gap_ab"]
        xc = xb + wb + cfg["gap_bc"]
        cfg["pb_x"] = xb - cfg["gap_ab"] + 0.018
        cfg["pc_x"] = xc - cfg["gap_bc"] + 0.010
        fig, axes, text_items, bars = m.build_figure(data, cfg)
        issues = m.check_layout_overlaps(fig, text_items, bars, axes)
        if not issues:
            best = fig
            break
        if any("ax0_ytick" in s for s in issues):
            cfg["left_a"] += 0.015; cfg["w_tot"] -= 0.015
        if any("ax1_ytick" in s or "panel_b" in s for s in issues):
            cfg["gap_ab"] += 0.012; cfg["w_tot"] -= 0.012
        if any("ax2_ylabel" in s or "panel_c" in s for s in issues):
            cfg["gap_bc"] += 0.008; cfg["w_tot"] -= 0.008
        if any("ax2_val" in s for s in issues):
            cfg["val_fs_c"] = max(6.2, cfg["val_fs_c"] - 0.3)
            cfg["w_bar_c"] = max(0.24, cfg["w_bar_c"] - 0.02)
            cfg["off_c"] = min(0.24, cfg["off_c"] + 0.01)
        if any("leg_text" in s or "CLIP(leg" in s for s in issues):
            cfg["leg_fs"] = max(7.0, cfg["leg_fs"] - 0.5)
            cfg["height"] = max(0.62, cfg["height"] - 0.02)
        if any("ax0_val" in s or "ax0_xtick" in s for s in issues):
            cfg["xlim_a"] = min(122.0, cfg["xlim_a"] + 3.0)
        if any("ax1_val" in s for s in issues):
            cfg["xlim_b"] = min(60.0, cfg["xlim_b"] + 3.0)
        if any("xlabel" in s for s in issues):
            cfg["bottom"] += 0.015; cfg["height"] -= 0.015
        plt.close(fig)
    assert best is not None, "Fig3 collision check failed"
    save_both(best, "Fig3", tight=False)


# ---------------- Fig. 4: Confusion & calibration (solid EPS-safe hist tint) ----------------
def make_fig4():
    m = load_mod("Fig06_confusion_calibration", "m_fig6")
    apply_journal_style()
    ssot = load_e00f_ssot()
    ssot_st = {r["tier"]: r for r in ssot["model_a_tier_specific_test"]}
    cfg = load_config()
    splits, _ = load_and_verify_splits(cfg)
    df_raw = pd.read_parquet(E00F_PARQUET)
    if "MMSCORE" in df_raw.columns:
        df_raw["MMSE"] = df_raw["MMSCORE"].fillna(df_raw["MMSE"])
        df_raw = df_raw.drop(columns=["MMSCORE"])
    df_te = get_time_axis_df(df_raw)
    df_te = df_te[df_te["subject_id"].isin(splits["test"])].copy().reset_index(drop=True)
    y_te = df_te["DX_label"].values
    assert len(df_te) == 3022

    probs_dict, cms = {}, {}
    for tier in ["T1b", "T2b", "T4"]:
        clf = CatBoostClassifier()
        clf.load_model(str(PRIVATE_DIR / f"e00f_weights/stager_tier_specific_{tier}_e00f.cbm"))
        T_val = float(ssot_st[tier]["val_temperature"])
        X = df_te[list(clf.feature_names_)].astype(float)
        p = m.softmax(clf.predict(X, prediction_type="RawFormulaVal"), T_val)
        probs_dict[tier] = p
        pr = p.argmax(axis=1)
        cm = np.zeros((3, 3), dtype=int)
        for i in range(3):
            for j in range(3):
                cm[i, j] = int(((y_te == i) & (pr == j)).sum())
        cms[tier] = cm

    fig = plt.figure(figsize=(W_DOUBLE_IN, 5.1), dpi=300)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.05], hspace=0.45, wspace=0.35, left=0.075, right=0.925, top=0.93, bottom=0.09)
    labels = ["CN", "MCI", "AD"]
    for idx, (tier, ltr) in enumerate([("T1b", "a"), ("T2b", "b"), ("T4", "c")]):
        ax = fig.add_subplot(gs[0, idx])
        cm = cms[tier]
        row_pct = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(row_pct, cmap="Blues", vmin=0.0, vmax=1.0)
        for i in range(3):
            for j in range(3):
                v = row_pct[i, j]
                col_txt = "white" if v > 0.55 else "#111111"
                ax.text(j, i, f"{v*100:.1f}%\n({cm[i,j]})", ha="center", va="center", fontsize=6.9, color=col_txt)
        ax.set_xticks([0, 1, 2]); ax.set_xticklabels(labels)
        ax.set_yticks([0, 1, 2]); ax.set_yticklabels(labels if idx == 0 else ["", "", ""])
        ax.set_xlabel(f"Predicted ({tier})")
        if idx == 0:
            ax.set_ylabel("True diagnosis")
        ax.spines["top"].set_visible(True); ax.spines["right"].set_visible(True)
        panel_label(ax, ltr, x=-0.18, y=1.06)

    gs_bot = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], hspace=0.45, wspace=0.42, left=0.085, right=0.905, top=0.93, bottom=0.09)
    for bidx, (tier, ltr, col) in enumerate([("T2b", "d", COL_CN), ("T4", "e", COL_AD)]):
        ax = fig.add_subplot(gs_bot[1, bidx])
        ax2 = ax.twinx()
        xs, accs, cnts, conf = m.reliability_bins(probs_dict[tier], y_te, n_bins=10)
        ece_v = ssot_st[tier]["tier_specific_ece"]
        T_v = ssot_st[tier]["val_temperature"]
        ax2.hist(conf, bins=np.linspace(0.3, 1.0, 15), color=_tint(col, 0.84), edgecolor=col, lw=0.4, zorder=0)
        ax2.set_ylabel("Test visits", fontsize=7.5, color="#555555")
        ax2.tick_params(axis="y", labelsize=7.0, colors="#555555")
        ax2.set_ylim(0, len(conf) * 0.65)
        ax2.spines["top"].set_visible(False)

        ax.set_zorder(ax2.get_zorder() + 1)
        ax.patch.set_visible(False)
        ax.plot([0.3, 1.0], [0.3, 1.0], "--", color="#555555", lw=0.8, label="Perfect calibration")
        m_ok = ~np.isnan(accs)
        ax.plot(xs[m_ok], accs[m_ok], "o-", color=col, lw=1.2, ms=4.5, label=f"{tier} (T={T_v:.3f}, ECE={ece_v:.4f})")
        ax.set_xlim(0.32, 1.02); ax.set_ylim(0.32, 1.02)
        ax.set_xlabel("Mean predicted confidence"); ax.set_ylabel("Empirical accuracy")
        ax.legend(frameon=False, loc="upper left", fontsize=7.3)
        panel_label(ax, ltr, x=-0.16, y=1.06)

    save_both(fig, "Fig4", tight=True, pad=0.05)


# ---------------- Fig. 5: TreeSHAP (2.4 light-to-dark colormap + pale = missing) ----------------
def make_fig5():
    apply_journal_style()
    shap_df = pd.read_csv(E00F_RESULTS / "treeshap_modality_comparison_e00e_vs_e00f.csv")
    t4_sh = shap_df[shap_df["model"] == "TierSpecific_T4"].set_index("modality")
    conv_sh = shap_df[shap_df["model"] == "Conv_AD_only_MCI_12m"].set_index("modality")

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
    sv = clf_t4.get_feature_importance(data=Pool(X_te), type="ShapValues")
    mean_abs_all = np.mean(np.abs(sv[:, :, :-1]), axis=(0, 1))
    top_idx = np.argsort(mean_abs_all)[::-1][:14]
    ad_shap = sv[:, 2, :-1]

    fig, axes = plt.subplots(1, 2, figsize=(W_DOUBLE_IN, 3.8), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.35]})
    plt.subplots_adjust(left=0.175, right=0.925, top=0.92, bottom=0.14, wspace=0.58)

    ax = axes[0]
    mods_order = ["CDR", "MMSE", "Other_Neuropsych", "FreeSurfer_MRI", "APOE4", "Demographics", "CSF_Biomarkers"]
    mod_lbls = {
        "CDR": "CDR (Global/SB)", "MMSE": "MMSE", "Other_Neuropsych": "FAQ/ADAS11/MoCA",
        "FreeSurfer_MRI": "Structural MRI", "APOE4": "APOE genotype",
        "Demographics": "Age/Sex/Edu", "CSF_Biomarkers": "CSF markers",
    }
    t4_shares = [float(t4_sh.loc[m, "e00f_share_pct"]) if m in t4_sh.index else 0.0 for m in mods_order]
    cv_shares = [float(conv_sh.loc[m, "e00f_share_pct"]) if m in conv_sh.index else 0.0 for m in mods_order]

    y = np.arange(len(mods_order))[::-1]
    h = 0.36
    ax.barh(y + h / 2, t4_shares, height=h, color=COL_CN, edgecolor="#222222", lw=0.5, label="Staging T4 (N=3,022)")
    ax.barh(y - h / 2, cv_shares, height=h, color=COL_AD, edgecolor="#222222", lw=0.5, hatch="//", label="Conv 12m MCI (N=707)")
    for yi, v1, v2 in zip(y, t4_shares, cv_shares):
        ax.text(v1 + 0.8, yi + h / 2, f"{v1:.1f}%", va="center", ha="left", fontsize=6.8)
        ax.text(v2 + 0.8, yi - h / 2, f"{v2:.1f}%", va="center", ha="left", fontsize=6.8)
    ax.set_yticks(y)
    ax.set_yticklabels([mod_lbls[m] for m in mods_order], fontsize=7.5)
    ax.set_xlabel("Share of mean |TreeSHAP| (%)")
    ax.set_xlim(0, 58)
    ax.legend(frameon=False, loc="lower right", fontsize=6.9)
    panel_label(ax, "a", x=-0.42)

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
    # Light-to-dark colormap (Blues 0.30..0.98) + pale neutral missing markers so greyscale preserves order & missing distinction
    cmap = LinearSegmentedColormap.from_list("BluesLT", plt.cm.Blues(np.linspace(0.30, 0.98, 256)))
    for rank, fi in enumerate(top_idx[::-1]):
        vals_x = ad_shap[sub_idx, fi]
        raw_v = X_te.iloc[sub_idx, fi].values.astype(float)
        notna_m = ~np.isnan(raw_v)
        jitter = rng.uniform(-0.26, 0.26, size=len(sub_idx))
        if (~notna_m).any():
            ax.scatter(vals_x[~notna_m], np.full((~notna_m).sum(), rank) + jitter[~notna_m],
                       facecolor="#F0F0F0", edgecolor="#BEBEBE", linewidths=0.25, s=5.5, zorder=1, rasterized=True)
        if notna_m.sum() > 5:
            q05, q95 = np.percentile(raw_v[notna_m], [5, 95])
            scaled = np.clip((raw_v[notna_m] - q05) / max(q95 - q05, 1e-6), 0.0, 1.0)
            cols_obs = cmap(scaled)
        else:
            cols_obs = cmap(np.full(notna_m.sum(), 0.5))
        if notna_m.any():
            ax.scatter(vals_x[notna_m], np.full(notna_m.sum(), rank) + jitter[notna_m],
                       facecolor=cols_obs, edgecolor="none", s=5.5, zorder=2, rasterized=True)

    ax.axvline(0.0, color="#333333", ls="--", lw=0.7)
    ax.set_yticks(np.arange(len(top_idx)))
    ax.set_yticklabels([nice_name.get(f_names[i], f_names[i]) for i in top_idx[::-1]], fontsize=7.2)
    ax.set_xlabel("TreeSHAP impact on AD class log-odds")
    sm_c = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    cb = fig.colorbar(sm_c, ax=ax, fraction=0.035, pad=0.02, ticks=[0, 1])
    cb.set_ticklabels(["Low", "High"])
    cb.ax.tick_params(labelsize=7.0)
    cb.set_label("Feature value (pale = missing)", fontsize=7.2)
    panel_label(ax, "b", x=-0.38)
    save_both(fig, "Fig5", tight=False)


# ---------------- Fig. 6: Forecasting MAE (solid EPS-safe bars) ----------------
def make_fig6():
    apply_journal_style()
    reg_df = pd.read_csv(E00F_RESULTS / "model_b_regression_final.csv")
    holm_df = pd.read_csv(E00F_RESULTS / "paired_contrasts_holm_final.csv")
    h_map = holm_df.set_index("contrast")["holm_p"].to_dict()

    fig, axes = plt.subplots(1, 3, figsize=(W_DOUBLE_IN, 3.1), dpi=300)
    plt.subplots_adjust(left=0.085, right=0.985, top=0.88, bottom=0.18, wspace=0.35)
    specs = [("MMSE", "MMSE MAE (points)", "a"), ("CDGLOBAL", "CDR-Global MAE (score)", "b"), ("TOTSCORE", "ADAS-Cog 11 MAE (points)", "c")]
    horizons = [6, 12, 24]
    x = np.arange(len(horizons))
    w = 0.26
    for idx, (tgt, ylabel, ltr) in enumerate(specs):
        ax = axes[idx]
        sub = reg_df[reg_df["target"] == tgt].set_index("horizon_m").loc[horizons]
        mae_m = sub["test_mae"].values
        err_lo = mae_m - sub["ci_lo"].values
        err_hi = sub["ci_hi"].values - mae_m
        mae_p = sub["persistence_mae"].values
        mae_s = sub["slope_mae"].values
        ax.bar(x - w, mae_m, width=w, color=COL_CN, edgecolor="#222222", lw=0.6,
               yerr=[err_lo, err_hi], error_kw={"ecolor": "#111111", "lw": 0.8, "capsize": 2.3}, label="Model B (CatBoost)")
        ax.bar(x, mae_p, width=w, color=COL_MCI, edgecolor="#222222", lw=0.6, hatch="//", label="Persistence")
        ax.bar(x + w, mae_s, width=w, color="#B2B2B2", edgecolor="#222222", lw=0.6, hatch="..", label="Linear slope")
        for xi, h, ytop in zip(x, horizons, sub["ci_hi"].values):
            hp = float(h_map[f"{tgt}@{h}m vs Persistence"])
            if hp < 0.05:
                tag = "**" if hp < 0.01 else "*"
                ax.text(xi - w, ytop + 0.03 * np.max(mae_s), tag, ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=COL_CN)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{h} mo\n(n={int(sub.loc[h, 'n_anchors'])})" for h in horizons], fontsize=7.6)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, np.max(mae_s) * 1.18)
        if idx == 0:
            ax.legend(frameon=False, loc="upper left", fontsize=7.0)
        panel_label(ax, ltr)
    save_both(fig, "Fig6", tight=False)


# ---------------- Fig. 7: Forecast quality (2.3 remove shrinkage note in Panel a) ----------------
def make_fig7():
    m = load_mod("Fig09_forecast_quality", "m_fig9")
    m.setup_fonts()
    d = m.load_all_data()
    d["tail_shrink"] = False  # 2.3: remove in-figure annotation "Predictions shrink toward zero"
    cfg = {"cov_fs": 7.0}
    fig, box_obs, line_segs, markers, bars = m.build_figure(d, include_cov_labels=True, cfg=cfg)
    issues = m.check_collisions(fig, box_obs, line_segs, markers, bars)
    if issues and any("c_err" in s or "TEXT_OVERLAP('9" in s or "TEXT_OVERLAP('8" in s for s in issues):
        plt.close(fig)
        fig, box_obs, line_segs, markers, bars = m.build_figure(d, include_cov_labels=False, cfg=cfg)
        issues = m.check_collisions(fig, box_obs, line_segs, markers, bars)
    assert not issues, f"Fig7 collision: {issues}"
    save_both(fig, "Fig7", tight=True, pad=0.08)


# ---------------- Fig. 8: Conversion risk (2.5 move Panel c legend to empty lower right) ----------------
def make_fig8():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_curve
    from _common.loaders import import_twin_constants
    from _common.metrics import compute_binary_calibration
    from E00_freeze.run import build_anchors_with_history
    from E00f_final.run_all import build_final_feature_tiers

    apply_journal_style()
    ssot = load_e00f_ssot()
    ssot_cv = {(r["definition"], int(r["horizon_m"])): r for r in ssot["conversion_label_audit_test"]}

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
    df_tr = df_time[df_time["subject_id"].isin(splits["train"])].copy()
    df_te = df_time[df_time["subject_id"].isin(splits["test"])].copy()

    roc_data, cal_data, q_ci_data = {}, {}, {}
    for h in [6, 12, 24]:
        anc_tr = build_anchors_with_history(df_tr, h, t2b_cols, cfg["horizon_tolerance_months"])
        anc_te = build_anchors_with_history(df_te, h, t2b_cols, cfg["horizon_tolerance_months"])
        tr_c = anc_tr[anc_tr["anchor_dx"] == 2].copy()
        te_c = anc_te[anc_te["anchor_dx"] == 2].copy()
        tr_c["converted_ad"] = (tr_c["future_dx"] == 3).astype(int)
        te_c["converted_ad"] = (te_c["future_dx"] == 3).astype(int)
        tr_c = tr_c.dropna(subset=["anchor_dx", "anchor_MMSE", "converted_ad"]).reset_index(drop=True)
        te_c = te_c.dropna(subset=["anchor_dx", "anchor_MMSE", "converted_ad"]).reset_index(drop=True)

        clf = CatBoostClassifier()
        clf.load_model(str(PRIVATE_DIR / f"e00f_weights/conv_iii_AD_only_MCI_only_{h}m_e00f.cbm"))
        yt = te_c["converted_ad"].values.astype(int)
        st = te_c["subject_id"].values
        probs = clf.predict_proba(te_c[feat_cols].astype(float))[:, 1]

        cal = compute_binary_calibration(yt, probs, n_bins=5)
        ref = ssot_cv[("iii_AD_only_MCI_only", h)]
        assert_close_ssot(f"Fig8_ECE_{h}m", cal["ece"], ref["ece"], 1e-3)
        fpr, tpr, _ = roc_curve(yt, probs)
        roc_data[h] = (fpr, tpr, ref["auroc"], ref["n_anchors"], ref["n_events"])
        if h == 12:
            lr_sm = LogisticRegression(random_state=42).fit(tr_c[["anchor_dx", "anchor_MMSE"]], tr_c["converted_ad"].astype(int))
            p_sm = lr_sm.predict_proba(te_c[["anchor_dx", "anchor_MMSE"]])[:, 1]
            fpr_b, tpr_b, _ = roc_curve(yt, p_sm)
            roc_data["12_sm"] = (fpr_b, tpr_b)
        cal_tbl = pd.DataFrame(cal["table"])
        cal_data[h] = (cal_tbl["pred_mean"].values, cal_tbl["obs_rate"].values, ref["ece"], ref["bss"])
        if h in {12, 24}:
            q_bins = pd.qcut(pd.Series(probs).rank(method="first"), 5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"])
            q_list = []
            for ql in ["Q1", "Q2", "Q3", "Q4", "Q5"]:
                qm = (q_bins == ql).values
                yq, sq = yt[qm], st[qm]
                pt, lo, hi = cluster_bootstrap_ci(sq, lambda idx, arr=yq: float(np.mean(arr[idx])), n_boot=1000, seed=42)
                q_list.append((ql, pt * 100, lo * 100, hi * 100, int(yq.sum())))
            q_ci_data[h] = q_list

    fig, axes = plt.subplots(1, 3, figsize=(W_DOUBLE_IN, 3.25), dpi=300)
    plt.subplots_adjust(left=0.085, right=0.985, top=0.79, bottom=0.18, wspace=0.36)
    h_cols = {6: COL_TEAL, 12: COL_CN, 24: COL_AD}

    ax = axes[0]
    ax.plot([0, 1], [0, 1], ":", color="#777777", lw=0.7, label="Stage-only (0.500)")
    ax.plot(roc_data["12_sm"][0], roc_data["12_sm"][1], "--", color=COL_MUTED, lw=1.0, label="12m Stage+MMSE (0.754)")
    for h in [6, 12, 24]:
        fpr, tpr, aucv, _, _ = roc_data[h]
        ax.plot(fpr, tpr, color=h_cols[h], lw=1.3, label=f"{h}m Model ({aucv:.3f})")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.legend(frameon=False, loc="lower right", fontsize=6.4)
    panel_label(ax, "a")

    ax = axes[1]
    xq = np.arange(5); w = 0.36
    q12, q24 = q_ci_data[12], q_ci_data[24]
    y12 = [v[1] for v in q12]; lo12 = [v[1] - v[2] for v in q12]; hi12 = [v[3] - v[1] for v in q12]
    y24 = [v[1] for v in q24]; lo24 = [v[1] - v[2] for v in q24]; hi24 = [v[3] - v[1] for v in q24]
    ax.bar(xq - w / 2, y12, width=w, color=COL_CN, edgecolor="#222222", lw=0.5,
           yerr=[lo12, hi12], error_kw={"ecolor": "#111111", "lw": 0.7, "capsize": 2.0}, label="12 mo (N=707, 74 ev)")
    ax.bar(xq + w / 2, y24, width=w, color=COL_AD, edgecolor="#222222", lw=0.5, hatch="//",
           yerr=[lo24, hi24], error_kw={"ecolor": "#111111", "lw": 0.7, "capsize": 2.0}, label="24 mo (N=523, 109 ev)")
    for i, (v1, v2) in enumerate(zip(q12, q24)):
        ax.text(i - w / 2, v1[1] + hi12[i] + 1.2, f"{v1[4]}", ha="center", va="bottom", fontsize=6.5, color=COL_CN)
        ax.text(i + w / 2, v2[1] + hi24[i] + 1.2, f"{v2[4]}", ha="center", va="bottom", fontsize=6.5, color=COL_AD)
    ax.set_xticks(xq); ax.set_xticklabels(["Q1", "Q2", "Q3", "Q4", "Q5"])
    ax.set_xlabel("Predicted risk quintile"); ax.set_ylabel("Observed AD conversion (%)")
    ax.set_ylim(0, 74)
    ax.legend(frameon=False, loc="upper left", fontsize=6.4)
    panel_label(ax, "b")

    ax = axes[2]
    ax.plot([0, 0.78], [0, 0.78], "--", color="#555555", lw=0.8, label="Perfect")
    for h, mk in [(6, "o"), (12, "s"), (24, "^")]:
        mp, ob, ecev, bssv = cal_data[h]
        ok = ~np.isnan(mp)
        ax.plot(mp[ok], ob[ok], marker=mk, ls="-", color=h_cols[h], lw=1.1, ms=4.2, label=f"{h}m (ECE={ecev:.3f}, BSS={bssv:+.2f})")
    ax.set_xlabel("Mean predicted risk"); ax.set_ylabel("Observed conversion fraction")
    ax.set_xlim(-0.02, 0.80); ax.set_ylim(-0.02, 0.80)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.45, 1.02), ncol=1, fontsize=5.9, handlelength=1.4)
    panel_label(ax, "c", y=1.22)
    save_both(fig, "Fig8", tight=False)


# ---------------- Fig. 9: Sequence comparison (2.3 remove panel titles) ----------------
def make_fig9():
    apply_journal_style()
    ssot = load_e00f_ssot()
    seq = ssot["sequence_comparison_test"]
    order = [
        ("BiLSTM_ZeroFill", "BiLSTM Zero-Fill", COL_MUTED, ""),
        ("BiLSTM_SentinelMask_neg999", "BiLSTM Sentinel (-999)", COL_MCI, "//"),
        ("BiLSTM_BinaryMask", "BiLSTM Binary Mask", COL_TEAL, "\\\\"),
        ("GRU_BinaryMask", "GRU Binary Mask", COL_PURPLE, ".."),
        ("CatBoost_NativeNaN", "CatBoost Native NaN", COL_CN, ""),
        ("Persistence_prev_DX", "Persistence (prev DX)", COL_AD, "xx"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(W_DOUBLE_IN, 3.05), dpi=300)
    plt.subplots_adjust(left=0.220, right=0.985, top=0.90, bottom=0.17, wspace=0.14)
    for ax, (task, ltr) in zip(axes, [("next_visit", "a"), ("current_visit", "b")]):
        sub = {r["model"]: r for r in seq if r["window_task"] == task}
        ys = np.arange(len(order))[::-1]
        for yi, (mk, lbl, col, ht) in zip(ys, order):
            r = sub[mk]
            acc, lo, hi = r["accuracy_pct"], r["acc_ci_lo_pct"], r["acc_ci_hi_pct"]
            ax.barh(yi, acc, height=0.60, color=col, edgecolor="#222222", lw=0.6, hatch=ht)
            ax.errorbar(acc, yi, xerr=[[acc - lo], [hi - acc]], fmt="none", ecolor="#111111", lw=1.0, capsize=2.5)
            ax.text(hi + 0.5, yi, f"{acc:.2f}%", va="center", ha="left", fontsize=7.4, fontweight="bold")
        ax.set_yticks(ys)
        if task == "next_visit":
            ax.set_yticklabels([x[1] for x in order], fontsize=7.8)
        else:
            ax.set_yticklabels([])
        ax.set_ylim(-0.55, len(order) - 0.45)
        ax.set_xlabel("Test accuracy (%)")
        ax.set_xlim(68, 97.5)
        panel_label(ax, ltr, x=-0.10 if task == "current_visit" else -0.35, y=1.03)
    save_both(fig, "Fig9", tight=False)


# ---------------- Fig. 10 (renamed from Fig11): Transition network (2.3 remove panel titles & footnote) ----------------
def make_fig10():
    m = load_mod("Fig13_transition", "m_fig13")
    m.setup_fonts()
    tmat = pd.read_csv(ENET_RESULTS / "n1_transition_matrices.csv")
    summ = pd.read_csv(ENET_RESULTS / "n1_summary_metrics.csv").set_index("stratum")
    ov = tmat[tmat["stratum"] == "Overall"]
    states = ["CN", "MCI", "AD"]
    P_emp = np.zeros((3, 3))
    P_12m = np.zeros((3, 3))
    # Recompute exact unrounded CTMC 12m matrix so 0.05955 -> 6.0% matches 0.060 in Section 5.5 cleanly
    from scipy.linalg import logm, expm
    P_counts = np.zeros((3, 3))
    for _, r in ov.iterrows():
        i, j = states.index(r["from_state"]), states.index(r["to_state"])
        P_emp[i, j] = float(r["row_prob"])
        P_counts[i, j] = float(r["count"])
    P_exact = P_counts / P_counts.sum(axis=1, keepdims=True)
    dt_mean = float(ov["mean_dt_months"].iloc[0])
    P_12m = expm(12.0 * (logm(P_exact) / dt_mean))

    # Use built fig then remove panel b & c titles and bottom footnote cleanly, preserving zero overlaps
    cfg = {"node_fs": 6.6, "edge_fs": 7.3}
    fig, bar_patches, err_pts, node_circles, arrow_sample_pts, edge_label_tags = m.build_figure(P_emp, P_12m, summ, cfg)
    # Remove panel titles & bottom footnote per 2.3 and make bbox opaque for EPS:
    remove_substrings = (
        "Observed (next visit",
        "Model estimate",
        "If patients can improve",
        "If improvement is ignored",
        "Model-based estimates from the transition probabilities",
    )
    for t in list(fig.texts):
        if any(s in t.get_text() for s in remove_substrings):
            t.remove()
    for ax in fig.axes:
        for t in list(ax.texts):
            if any(s in t.get_text() for s in remove_substrings):
                t.remove()
            elif t.get_bbox_patch() is not None:
                t.get_bbox_patch().set_alpha(1.0)
    issues = m.check_overlaps(fig, bar_patches, err_pts, node_circles, arrow_sample_pts, edge_label_tags)
    assert not issues, f"Fig10 collision: {issues}"
    save_both(fig, "Fig10", tight=False)


# ---------------- Fig. 11 (renamed from Fig12): Interaction network (2.3 no stats text, 2.4 distinct shapes, EPS-safe) ----------------
def make_fig11():
    m = load_mod("Fig14_interaction_network", "m_fig14")
    m.setup_fonts()
    mat_df = pd.read_csv(ENET_RESULTS / "n2_interaction_matrix_31x31.csv", index_col=0)
    nodes_df = pd.read_csv(ENET_RESULTS / "n2_node_metrics.csv")
    edges_df = pd.read_csv(ENET_RESULTS / "n2_all_edges_ranked.csv")
    with open(ENET_RESULTS / "network_summary.json", "r", encoding="utf-8") as f:
        n2_sum = json.load(f)["n2_summary"]

    feats_31 = list(mat_df.columns)
    M = mat_df.loc[feats_31, feats_31].copy()
    pairs = []
    for i in range(len(feats_31)):
        for j in range(i + 1, len(feats_31)):
            w = float(M.iloc[i, j])
            if w > 0:
                pairs.append((feats_31[i], feats_31[j], w))
    edges = pd.DataFrame(pairs, columns=["feature_1", "feature_2", "interaction_strength"]).sort_values("interaction_strength", ascending=False).reset_index(drop=True)
    deg_map = nodes_df.set_index("feature")["weighted_degree"].to_dict()
    comm_map = nodes_df.set_index("feature")["consensus_louvain_comm"].astype(int).to_dict()
    deg_max = max(deg_map.values())

    nodes_ord = nodes_df.sort_values(by=["consensus_louvain_comm", "weighted_degree"], ascending=[True, False]).reset_index(drop=True)
    order_feats = list(nodes_ord["feature"])
    top5_raw = nodes_df.sort_values("weighted_degree", ascending=False)["feature"].head(5).tolist()
    hub_ring_order = [top5_raw[0], top5_raw[3], top5_raw[1], top5_raw[4], top5_raw[2]]
    hub_set = set(hub_ring_order)

    outer_groups = []
    for cid in [2, 1, 3, 0]:
        grp = [f for f in nodes_ord[nodes_ord["consensus_louvain_comm"] == cid]["feature"].tolist() if f not in hub_set]
        if grp:
            outer_groups.append((cid, grp))

    n_outer = sum(len(g) for _, g in outer_groups)
    gap_deg = 14.0
    step_deg = (360.0 - gap_deg * len(outer_groups)) / n_outer
    cur_deg = 62.0
    xc, yc = 0.11, 0.16
    hub_r = 0.25
    pos = {}
    outer_angles_deg = {}
    for _, grp in outer_groups:
        for f in grp:
            ang_rad = np.deg2rad(cur_deg)
            pos[f] = (xc + 1.0 * np.cos(ang_rad), yc + 1.0 * np.sin(ang_rad))
            outer_angles_deg[f] = cur_deg % 360.0
            cur_deg += step_deg
        cur_deg += gap_deg

    for k, f in enumerate(hub_ring_order):
        ang = np.deg2rad(90.0 + k * 72.0)
        pos[f] = (xc + hub_r * np.cos(ang), yc + hub_r * np.sin(ang))

    COMM_MARKERS = {2: "o", 1: "s", 3: "^", 0: "D"}  # Distinct shapes for B&W readability

    fig = plt.figure(figsize=(W_DOUBLE_IN, 4.10), dpi=300)
    ax_a = fig.add_axes([0.015, 0.135, 0.440, 0.810])
    ax_b = fig.add_axes([0.525, 0.195, 0.355, 0.720])
    ax_a.set_xlim(-1.70, 1.54); ax_a.set_ylim(-1.74, 1.48)
    ax_a.set_aspect("equal", adjustable="box"); ax_a.axis("off")

    top60 = edges.head(60).copy()
    max_w = float(top60["interaction_strength"].max())
    for e_idx in range(len(top60) - 1, -1, -1):
        row = top60.iloc[e_idx]
        x1, y1 = pos[row["feature_1"]]; x2, y2 = pos[row["feature_2"]]
        w = float(row["interaction_strength"])
        is_top5 = e_idx < 5
        lw = 0.35 + 2.55 * (w / max_w)
        col = "#222222" if is_top5 else "#C0C0C0"
        rad = 0.08 if e_idx % 2 == 0 else -0.08
        arr = patches.FancyArrowPatch((x1, y1), (x2, y2), connectionstyle=f"arc3,rad={rad}",
                                      arrowstyle="-", linewidth=lw, color=col, zorder=2 if is_top5 else 1)
        ax_a.add_patch(arr)

    for f in order_feats:
        x, y = pos[f]
        sz = m.node_size_pt2(deg_map[f], deg_max)
        cid = comm_map[f]
        ax_a.scatter(x, y, s=sz, marker=COMM_MARKERS[cid], color=m.COMM_COLORS[cid],
                     edgecolors="#222222", linewidths=0.65, zorder=3)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    dpi = fig.dpi
    px_per_data = ax_a.transData.transform((1.0, 0.0))[0] - ax_a.transData.transform((0.0, 0.0))[0]
    node_centers_r_px, node_r_data_map = [], {}
    for f in order_feats:
        dc = ax_a.transData.transform(pos[f])
        sz = m.node_size_pt2(deg_map[f], deg_max)
        r_px = np.sqrt(sz / np.pi) * (dpi / 72.0)
        node_centers_r_px.append((f, dc[0], dc[1], r_px))
        node_r_data_map[f] = r_px / px_per_data

    hub_lbl_objs = []
    for f in hub_ring_order:
        x, y = pos[f]
        ang = np.arctan2(y - yc, x - xc)
        r_d = node_r_data_map[f]
        lx = x + (r_d + 0.048) * np.cos(ang); ly = y + (r_d + 0.048) * np.sin(ang)
        ha = "left" if np.cos(ang) >= -0.15 else "right"
        va = "bottom" if np.sin(ang) >= 0.0 else "top"
        t_h = ax_a.text(lx, ly, m.SHORT_LABELS[f], fontsize=6.5, fontweight="bold", ha=ha, va=va, color="#111111",
                        bbox={"boxstyle": "round,pad=0.06", "fc": "white", "ec": "none"}, zorder=5)
        hub_lbl_objs.append((f, ang, lx, ly, t_h))
    fig.canvas.draw()
    for i in range(len(hub_lbl_objs)):
        _, _, _, _, t1 = hub_lbl_objs[i]; b1 = t1.get_window_extent(renderer=renderer)
        for j in range(i + 1, len(hub_lbl_objs)):
            _, ang2, lx2, ly2, t2 = hub_lbl_objs[j]; b2 = t2.get_window_extent(renderer=renderer)
            if b1.overlaps(b2):
                t2.set_position((lx2 - 0.11 * np.sin(ang2), ly2 + 0.11 * np.cos(ang2)))

    for f, deg_ang in outer_angles_deg.items():
        rad_a = np.deg2rad(deg_ang)
        r_lbl = 1.0 + max(0.095, node_r_data_map[f] + 0.052)
        lx, ly = xc + r_lbl * np.cos(rad_a), yc + r_lbl * np.sin(rad_a)
        on_left = 90.0 < deg_ang < 270.0
        rot = deg_ang - 180.0 if on_left else deg_ang
        ha = "right" if on_left else "left"
        ax_a.text(lx, ly, m.SHORT_LABELS[f], fontsize=6.5, color="#111111", ha=ha, va="center", rotation=rot, rotation_mode="anchor", zorder=5)

    top5_lines = [f"{m.SHORT_LABELS[edges.iloc[k]['feature_1']]}-{m.SHORT_LABELS[edges.iloc[k]['feature_2']]} {edges.iloc[k]['interaction_strength']:.2f}" for k in range(5)]
    ax_a.text(0.00, 0.00, "\n".join(top5_lines), transform=ax_a.transAxes, fontsize=6.4, va="bottom", ha="left",
              color="#222222", linespacing=1.18, bbox={"boxstyle": "round,pad=0.22", "fc": "#FAFAFA", "ec": "#CCCCCC", "lw": 0.6}, zorder=6)

    # Panel b heatmap
    M_ord = np.log1p(M.loc[order_feats, order_feats].values)
    M_masked = np.ma.masked_where(np.eye(len(order_feats), dtype=bool), M_ord)
    cmap_hm = plt.cm.YlOrRd.copy(); cmap_hm.set_bad(color="#D8D8D8")
    im = ax_b.imshow(M_masked, cmap=cmap_hm, vmin=0.0, interpolation="nearest")
    ax_b.set_xticks(np.arange(-0.5, 31, 1), minor=True); ax_b.set_yticks(np.arange(-0.5, 31, 1), minor=True)
    ax_b.grid(which="minor", color="white", linestyle="-", linewidth=0.2); ax_b.tick_params(which="minor", length=0)
    comms_arr = nodes_ord["consensus_louvain_comm"].values
    for idx_f, cid in enumerate(comms_arr):
        col_c = m.COMM_COLORS[int(cid)]
        ax_b.add_patch(patches.Rectangle((-1.18, idx_f - 0.5), 0.60, 1.0, facecolor=col_c, edgecolor="none", zorder=4))
        ax_b.add_patch(patches.Rectangle((idx_f - 0.5, -1.18), 1.0, 0.60, facecolor=col_c, edgecolor="none", zorder=4))
    for idx_b in range(1, len(comms_arr)):
        if comms_arr[idx_b] != comms_arr[idx_b - 1]:
            ax_b.axhline(idx_b - 0.5, color="#444444", lw=0.8, ls="--", zorder=5)
            ax_b.axvline(idx_b - 0.5, color="#444444", lw=0.8, ls="--", zorder=5)
    hm_ticks = [m.HEATMAP_LABELS[f] for f in order_feats]
    ax_b.set_xticks(np.arange(len(order_feats))); ax_b.set_xticklabels(hm_ticks, rotation=90, fontsize=6.0, ha="center")
    ax_b.set_yticks(np.arange(len(order_feats))); ax_b.set_yticklabels(hm_ticks, fontsize=6.0, va="center")
    ax_b.set_xlim(-1.25, 30.5); ax_b.set_ylim(30.5, -1.25); ax_b.set_aspect("equal", adjustable="box")

    abeta_idx = order_feats.index("ABETA")
    ax_b.annotate("CSF Abeta42: no interactions", xy=(abeta_idx, -1.20), xytext=(abeta_idx + 1.5, -2.5),
                  xycoords="data", textcoords="data", fontsize=6.2, color="#444444", va="bottom", ha="left",
                  arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.5}, annotation_clip=False)

    fig.canvas.draw()
    bb_b = ax_b.get_position()
    cax_b = fig.add_axes([bb_b.x1 + 0.014, bb_b.y0, 0.15 / W_DOUBLE_IN, bb_b.height])
    cb = fig.colorbar(im, cax=cax_b)
    cb.set_label("log(1 + interaction strength)", fontsize=7.0, labelpad=3)
    cb.ax.tick_params(labelsize=6.0, width=0.5, length=2.0)

    leg_handles = [
        Line2D([0], [0], marker=COMM_MARKERS[2], color="w", markerfacecolor=m.COMM_COLORS[2], markeredgecolor="#222222", markersize=5.0, label="Comm. 2 (Cog./CDR)"),
        Line2D([0], [0], marker=COMM_MARKERS[1], color="w", markerfacecolor=m.COMM_COLORS[1], markeredgecolor="#222222", markersize=5.0, label="Comm. 1 (APOE/Bio)"),
        Line2D([0], [0], marker=COMM_MARKERS[3], color="w", markerfacecolor=m.COMM_COLORS[3], markeredgecolor="#222222", markersize=5.2, label="Comm. 3 (Atrophy/Edu)"),
        Line2D([0], [0], marker=COMM_MARKERS[0], color="w", markerfacecolor=m.COMM_COLORS[0], markeredgecolor="#222222", markersize=4.6, label="Isolated (Abeta42)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#DDDDDD", markeredgecolor="#333333", markersize=4.0, label="Deg. 5"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#DDDDDD", markeredgecolor="#333333", markersize=8.0, label="Deg. 40"),
    ]
    fig.legend(handles=leg_handles, loc="lower center", bbox_to_anchor=(0.50, 0.008),
               ncol=6, frameon=False, fontsize=6.1, handletextpad=0.3, columnspacing=0.6)
    fig.text(0.010, 0.945, "a", fontsize=10.0, fontweight="bold", ha="left", va="bottom", color="#000000")
    fig.text(bb_b.x0 - 0.055, 0.945, "b", fontsize=10.0, fontweight="bold", ha="left", va="bottom", color="#000000")

    issues = m.check_overlaps(fig, node_centers_r_px, ax_a)
    assert not issues, f"Fig11 collision: {issues[:10]}"
    save_both(fig, "Fig11", tight=False)


# ---------------- Fig. 12 (renamed from Fig13): Confirmation (2.3 no titles, 2.5 wide margin) ----------------
def make_fig12():
    m = load_mod("Fig15_confirmation", "m_fig15")
    m.setup_fonts()
    e09_st = pd.read_csv(E09_RESULTS / "e09_staging.csv").set_index("tier")
    e09_m8 = pd.read_csv(E09_RESULTS / "e09_confirmation_holm_m8.csv").set_index("contrast")
    e09_sh = pd.read_csv(E09_RESULTS / "phase_distribution_shift.csv").set_index("cohort_slice")
    e09_rep = pd.read_csv(E09_RESULTS / "e09_replication_summary.csv").set_index("claim_id")
    e00f_st = pd.read_csv(E00F_RESULTS / "model_a_tiers_final.csv").set_index("tier")
    e00f_hm = pd.read_csv(E00F_RESULTS / "paired_contrasts_holm_final.csv").set_index("contrast")

    fig = plt.figure(figsize=(W_DOUBLE_IN, 3.30), dpi=300)
    # 2.5: generous gap between ax_a (ends 0.258) and ax_b (starts 0.440) -> 0.182 width for concise yticklabels!
    ax_a = fig.add_axes([0.070, 0.250, 0.188, 0.600])
    ax_b = fig.add_axes([0.440, 0.250, 0.215, 0.600])
    ax_c = fig.add_axes([0.815, 0.250, 0.165, 0.600])

    bar_patches, ci_whiskers = [], []
    tiers_c1 = ["T2b", "T3", "T4"]
    xa = np.arange(len(tiers_c1), dtype=float); w_a = 0.36
    f_vals = [float(e00f_st.loc[t, "tier_specific_macro_f1"]) for t in tiers_c1]
    f_lo = [f_vals[i] - float(e00f_st.loc[t, "ci_lo"]) for i, t in enumerate(tiers_c1)]
    f_hi = [float(e00f_st.loc[t, "ci_hi"]) - f_vals[i] for i, t in enumerate(tiers_c1)]
    c_vals = [float(e09_st.loc[t, "macro_f1"]) for t in tiers_c1]
    c_lo = [c_vals[i] - float(e09_st.loc[t, "ci_lo"]) for i, t in enumerate(tiers_c1)]
    c_hi = [float(e09_st.loc[t, "ci_hi"]) - c_vals[i] for i, t in enumerate(tiers_c1)]
    ax_a.yaxis.grid(True, color=m.GRID_GRAY, linewidth=0.4, zorder=0)
    b1a = ax_a.bar(xa - w_a / 2, f_vals, width=w_a, color=COL_CN, edgecolor="#222222", lw=0.6,
                   yerr=[f_lo, f_hi], error_kw={"ecolor": "#111111", "lw": 0.8, "capsize": 2.0}, zorder=2)
    b2a = ax_a.bar(xa + w_a / 2, c_vals, width=w_a, color=COL_AD, edgecolor="#222222", lw=0.6, hatch="//",
                   yerr=[c_lo, c_hi], error_kw={"ecolor": "#111111", "lw": 0.8, "capsize": 2.0}, zorder=2)
    bar_patches.extend([(ax_a, p, "a_main") for p in b1a.patches] + [(ax_a, p, "a_conf") for p in b2a.patches])

    c1_rep_map = {"T2b": str(e09_rep.loc["C1_T2b", "replicates"]), "T3": str(e09_rep.loc["C1_ECE_T3", "replicates"]), "T4": str(e09_rep.loc["C1_T4", "replicates"])}
    for xi, t in zip(xa, tiers_c1):
        is_yes = c1_rep_map[t] == "Yes"
        col_v = m.SIG_GREEN if is_yes else m.FAIL_RED
        ax_a.annotate("Yes" if is_yes else "No", xy=(xi, 1.02), xycoords=("data", "axes fraction"),
                      ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=col_v,
                      bbox={"boxstyle": "round,pad=0.14", "fc": "#E8F7F2" if is_yes else "#FDECEA", "ec": col_v, "lw": 0.5},
                      annotation_clip=False)

    ax_a.annotate("ECE\n(M | C)", xy=(-0.56, -0.155), xycoords=("data", "axes fraction"), ha="right", va="top", fontsize=5.8, color="#555555", fontweight="bold", annotation_clip=False)
    for xi, t in zip(xa, tiers_c1):
        ax_a.annotate(f"{float(e00f_st.loc[t, 'tier_specific_ece']):.3f} |\n{float(e09_st.loc[t, 'ece']):.3f}",
                      xy=(xi, -0.155), xycoords=("data", "axes fraction"), ha="center", va="top", fontsize=6.0, color="#555555", annotation_clip=False)
    ax_a.set_xticks(xa); ax_a.set_xticklabels(tiers_c1, fontsize=7.5)
    ax_a.set_xlim(-0.55, 2.55); ax_a.set_ylim(0.50, 0.85)
    ax_a.set_yticks([0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85])
    ax_a.set_yticklabels([f"{v:.2f}" for v in [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]], fontsize=7.0)
    ax_a.set_ylabel("Macro-F1", fontsize=8.0, labelpad=2)

    # Panel b
    c_items = [
        ("MMSE@12m vs Persistence", "MMSE@12m vs Persistence", -1.0, 0.25),
        ("MMSE@24m vs Persistence", "MMSE@24m vs Persistence", -1.0, 0.25),
        ("TOTSCORE@12m vs Persistence", "TOTSCORE@12m vs Persistence", -1.0, 0.50),
        ("TOTSCORE@24m vs Persistence", "TOTSCORE@24m vs Persistence", -1.0, 0.50),
        ("Primary: AD-only (MCI) @12m vs Stage+MMSE_LogReg", "Primary AD-only (MCI) @12m vs Stage+MMSE_LogReg", 1.0, 0.25),
        ("Primary: AD-only (MCI) @12m vs Stage_only_LogReg", "Primary AD-only (MCI) @12m vs Stage_only_LogReg", 1.0, 0.45),
        ("Primary: AD-only (MCI) @24m vs Stage+MMSE_LogReg", "Primary AD-only (MCI) @24m vs Stage+MMSE_LogReg", 1.0, 0.25),
        ("Primary: AD-only (MCI) @24m vs Stage_only_LogReg", "Primary AD-only (MCI) @24m vs Stage_only_LogReg", 1.0, 0.45),
    ]
    y_rows = [8.2, 7.2, 6.2, 5.2, 3.0, 2.0, 1.0, 0.0]
    all_ci_pts, plotted_b = [], []
    for yi, (k0, k9, sign, scale) in zip(y_rows, c_items):
        r0, r9 = e00f_hm.loc[k0], e09_m8.loc[k9]
        v0 = sign * float(r0["delta"]) / scale
        lo0, hi0 = sorted([sign * float(r0["ci_lo"]) / scale, sign * float(r0["ci_hi"]) / scale])
        v9 = sign * float(r9["delta"]) / scale
        lo9, hi9 = sorted([sign * float(r9["ci_lo"]) / scale, sign * float(r9["ci_hi"]) / scale])
        all_ci_pts.extend([lo0, hi0, lo9, hi9])
        plotted_b.append((yi, m.CONTRAST_MAP[k0], v0, lo0, hi0, v9, lo9, hi9, bool(r9["replicates"])))
    span_b = max(all_ci_pts) - min(all_ci_pts)
    x_lim_b = (min(all_ci_pts) - 0.12 * span_b, max(all_ci_pts) + 0.12 * span_b)
    ax_b.xaxis.grid(True, color=m.GRID_GRAY, linewidth=0.4, zorder=0)
    ax_b.axvline(0.0, color="#333333", ls="--", lw=0.8, zorder=1)
    ax_b.axhline(4.65, color="#CCCCCC", ls="-", lw=0.6, zorder=1)
    for yi, lbl, v0, lo0, hi0, v9, lo9, hi9, rep_ok in plotted_b:
        if not rep_ok:
            ax_b.axhspan(yi - 0.42, yi + 0.42, color=m.FAIL_BAND, zorder=0)
        ax_b.errorbar(v0, yi + 0.14, xerr=[[v0 - lo0], [hi0 - v0]], fmt="o", ms=3.5, color=COL_CN, ecolor=COL_CN, elinewidth=1.0, capsize=0, zorder=3)
        ax_b.errorbar(v9, yi - 0.14, xerr=[[v9 - lo9], [hi9 - v9]], fmt="s", ms=3.5, color=COL_AD, ecolor=COL_AD, elinewidth=1.0, capsize=0, zorder=3)
        ci_whiskers.extend([(ax_b, lo0, hi0, yi + 0.14, f"{lbl}_main"), (ax_b, lo9, hi9, yi - 0.14, f"{lbl}_conf")])
        ax_b.annotate("Yes" if rep_ok else "No", xy=(1.03, yi), xycoords=("axes fraction", "data"),
                      va="center", ha="left", fontsize=7.0, fontweight="bold", color=m.SIG_GREEN if rep_ok else m.FAIL_RED, annotation_clip=False)
    ax_b.annotate("C2 Forecast vs persistence", xy=(0.02, 9.25), xycoords=("axes fraction", "data"),
                  va="center", ha="left", fontsize=6.4, fontweight="bold", color="#222222", bbox=dict(facecolor="white", edgecolor="none", pad=0.5), zorder=4)
    ax_b.annotate("C3 Conversion AUROC", xy=(0.02, 4.00), xycoords=("axes fraction", "data"),
                  va="center", ha="left", fontsize=6.4, fontweight="bold", color="#222222", bbox=dict(facecolor="white", edgecolor="none", pad=0.5), zorder=4)
    ax_b.annotate("Replicates", xy=(1.03, 1.015), xycoords=("axes fraction", "axes fraction"),
                  va="bottom", ha="left", fontsize=6.5, fontweight="bold", color="#222222", annotation_clip=False)
    ax_b.set_yticks(y_rows); ax_b.set_yticklabels([x[1] for x in plotted_b], fontsize=6.7, ha="right")
    ax_b.set_ylim(-0.45, 9.85); ax_b.set_xlim(x_lim_b)
    ax_b.set_xticks([0.0, 0.5, 1.0]); ax_b.set_xticklabels(["0.0", "0.5", "1.0"], fontsize=7.0)
    ax_b.set_xlabel("Normalized gain (+ = better)", fontsize=8.0, labelpad=3)

    # Panel c
    dev_r = e09_sh.loc["Development (ADNI1+GO)"]; conf_r = e09_sh.loc["Confirmation (ADNI2+3)"]
    comp_items = [
        ("Female", float(dev_r["female_pct"]), float(conf_r["female_pct"])),
        ("Base CN", float(dev_r["bl_CN_pct"]), float(conf_r["bl_CN_pct"])),
        ("Base MCI", float(dev_r["bl_MCI_pct"]), float(conf_r["bl_MCI_pct"])),
        ("CSF observed", float(dev_r["csf_visit_pct"]), float(conf_r["csf_visit_pct"])),
        ("MRI observed", float(dev_r["mri_visit_pct"]), float(conf_r["mri_visit_pct"])),
    ]
    yc = np.arange(len(comp_items), dtype=float)[::-1]; bh = 0.36
    ax_c.xaxis.grid(True, color=m.GRID_GRAY, linewidth=0.4, zorder=0)
    bc1 = ax_c.barh(yc + bh / 2, [x[1] for x in comp_items], height=bh, color=COL_CN, edgecolor="#222222", lw=0.6, zorder=2)
    bc2 = ax_c.barh(yc - bh / 2, [x[2] for x in comp_items], height=bh, color=COL_AD, edgecolor="#222222", lw=0.6, hatch="//", zorder=2)
    bar_patches.extend([(ax_c, p, "c_dev") for p in bc1.patches] + [(ax_c, p, "c_conf") for p in bc2.patches])
    for yi, (_, dv, cv) in zip(yc, comp_items):
        ax_c.text(dv + 1.5, yi + bh / 2, f"{dv:.1f}", va="center", ha="left", fontsize=6.2, color="#111111")
        ax_c.text(cv + 1.5, yi - bh / 2, f"{cv:.1f}", va="center", ha="left", fontsize=6.2, color="#111111")
    ax_c.set_yticks(yc); ax_c.set_yticklabels([x[0] for x in comp_items], fontsize=7.0, ha="right")
    ax_c.set_xlim(0, 102); ax_c.set_xticks([0, 20, 40, 60, 80, 100]); ax_c.set_xticklabels(["0", "20", "40", "60", "80", "100"], fontsize=6.5)
    ax_c.set_xlabel("Consultations (%)", fontsize=7.5, labelpad=3)

    leg_handles = [
        Patch(facecolor=COL_CN, edgecolor="#222222", lw=0.6, label="Main test / Development (ADNI1/GO)"),
        Patch(facecolor=COL_AD, edgecolor="#222222", lw=0.6, hatch="//", label="Confirmation (ADNI2/ADNI3)"),
    ]
    fig.legend(handles=leg_handles, loc="lower center", bbox_to_anchor=(0.50, 0.015), ncol=2, frameon=False, fontsize=7.5)
    for let, lx in [("a", 0.012), ("b", 0.300), ("c", 0.720)]:
        fig.text(lx, 0.915, let, fontsize=10.5, fontweight="bold", ha="left", va="bottom", color="#000000")

    issues = m.check_collisions(fig, bar_patches, ci_whiskers, x_lim_b)
    assert not issues, f"Fig12 collision: {issues}"
    save_both(fig, "Fig12", tight=False)


# ---------------- Fig. 13 (renamed from Fig10/C1): Forest Holm (1.4 T4 label, 2.3 no titles, 2.4 filled/hollow, 2.5 <=174x234) ----------------
def make_fig13():
    m = load_mod("Fig11_forest_holm", "m_fig11")
    m.setup_fonts()
    # Fix 1.4: MRI plus CSF (T4) wording cleanly
    m.CONTRAST_LABELS["Forecast 12m MMSE: +MRI vs Base (all valid test anchors)"] = "+MRI/CSF (T4) vs Base, all"
    m.CONTRAST_LABELS["Forecast 12m MMSE: +MRI vs Base (mri_obs==1 anchors only)"] = "+MRI/CSF (T4) vs Base, MRI-obs"

    df = pd.read_csv(E00F_RESULTS / "paired_contrasts_holm_final.csv")
    assert len(df) == 47
    fig = plt.figure(figsize=(W_DOUBLE_IN, 8.10), dpi=300)  # 174 x 205.7 mm <= 174 x 234 mm

    w_ax = 0.145
    col_a_x = 0.228
    col_b_x = 0.735
    top_y, top_h = 0.610, 0.315
    bot_y, bot_h = 0.085, 0.455
    ax_a = fig.add_axes([col_a_x, top_y, w_ax, top_h])
    ax_b = fig.add_axes([col_b_x, top_y, w_ax, top_h])
    ax_c = fig.add_axes([col_a_x, bot_y, w_ax, bot_h])
    ax_d = fig.add_axes([col_b_x, bot_y, w_ax, bot_h])

    def plot_fpanel(ax, sub, xlabel, x_ticks, x_lim, is_conversion=False):
        ci_boxes = []
        if not is_conversion:
            sub_ord = sub.iloc[::-1].reset_index(drop=True)
            y_top, y_bot = float(len(sub_ord) - 0.5), -0.5
            yticks, ylabels = [], []
            for yi, (_, r) in enumerate(sub_ord.iterrows()):
                if yi % 2 == 0:
                    ax.axhspan(yi - 0.5, yi + 0.5, color=m.BAND_GRAY, zorder=0)
                sig = bool(r["holm_sig_p05"])
                col = m.SIG_BLUE if sig else m.NS_GRAY
                mfc = col if sig else "white"
                ax.errorbar(r["delta"], yi, xerr=[[r["delta"] - r["ci_lo"]], [r["ci_hi"] - r["delta"]]],
                            fmt="s", ms=4.0, mfc=mfc, mec=col, mew=1.05, color=col, ecolor=col, elinewidth=1.0, capsize=0, zorder=3)
                lbl_short = m.CONTRAST_LABELS[r["contrast"]]
                ci_boxes.append((ax, r["ci_lo"], r["ci_hi"], yi, lbl_short))
                p_str = f"{m.fmt_p(r['p_perm'])} / {m.fmt_p(r['holm_p'])}"
                ax.annotate(p_str, xy=(1.03, yi), xycoords=("axes fraction", "data"), va="center", ha="left",
                            fontsize=6.5, family="monospace", color="#111111" if sig else "#555555",
                            fontweight="bold" if sig else "normal", annotation_clip=False)
                yticks.append(yi); ylabels.append(lbl_short)
        else:
            horizons = [("6-month", "@6m"), ("12-month", "@12m"), ("24-month", "@24m")]
            row_step, grp_header_step, sep_gap = 0.96, 0.95, 0.45
            entries, hdr_rows, sep_ys = [], [], []
            y_cursor = 0.0
            for g_idx, (h_lbl, h_tok) in enumerate(horizons):
                if g_idx > 0:
                    sep_ys.append(y_cursor + row_step * 0.5 - sep_gap * 0.5)
                    y_cursor -= sep_gap
                hdr_rows.append((h_lbl, y_cursor)); y_cursor -= grp_header_step
                for _, r in sub[sub["contrast"].str.contains(h_tok, regex=False)].iterrows():
                    entries.append((y_cursor, r)); y_cursor -= row_step
            shift = -min(y for y, _ in entries)
            entries = [(y + shift, r) for y, r in entries]
            hdr_rows = [(lbl, hy + shift) for lbl, hy in hdr_rows]
            sep_ys = [sy + shift for sy in sep_ys]
            y_top = max(hy for _, hy in hdr_rows) + 0.55
            y_bot = min(y for y, _ in entries) - 0.55
            yticks, ylabels = [], []
            for idx, (yi, r) in enumerate(entries):
                if idx % 2 == 0:
                    ax.axhspan(yi - 0.45, yi + 0.45, color=m.BAND_GRAY, zorder=0)
                sig = bool(r["holm_sig_p05"])
                col = m.SIG_BLUE if sig else m.NS_GRAY
                mfc = col if sig else "white"
                ax.errorbar(r["delta"], yi, xerr=[[r["delta"] - r["ci_lo"]], [r["ci_hi"] - r["delta"]]],
                            fmt="s", ms=4.0, mfc=mfc, mec=col, mew=1.05, color=col, ecolor=col, elinewidth=1.0, capsize=0, zorder=3)
                lbl_short = m.CONTRAST_LABELS[r["contrast"]]
                ci_boxes.append((ax, r["ci_lo"], r["ci_hi"], yi, lbl_short))
                p_str = f"{m.fmt_p(r['p_perm'])} / {m.fmt_p(r['holm_p'])}"
                ax.annotate(p_str, xy=(1.03, yi), xycoords=("axes fraction", "data"), va="center", ha="left",
                            fontsize=6.5, family="monospace", color="#111111" if sig else "#555555",
                            fontweight="bold" if sig else "normal", annotation_clip=False)
                yticks.append(yi); ylabels.append(lbl_short)
            for sy in sep_ys:
                ax.axhline(sy, color="#C0C0C0", lw=0.6, ls="-", zorder=1)
            for h_lbl, hy in hdr_rows:
                ax.annotate(h_lbl, xy=(-0.03, hy), xycoords=("axes fraction", "data"), va="center", ha="right",
                            fontsize=6.8, fontweight="bold", color="#111111", annotation_clip=False)
        ax.axvline(0.0, color="#333333", ls="--", lw=0.8, zorder=1)
        ax.set_yticks(yticks); ax.set_yticklabels(ylabels, fontsize=7.0, ha="right")
        ax.set_ylim(y_bot, y_top); ax.set_xlim(x_lim); ax.set_xticks(x_ticks)
        ax.tick_params(axis="x", labelsize=7.0); ax.set_xlabel(xlabel, fontsize=8.0, labelpad=3); ax.grid(False)
        ax.annotate("p / p_Holm", xy=(1.03, 1.005), xycoords=("axes fraction", "axes fraction"),
                    va="bottom", ha="left", fontsize=6.5, fontweight="bold", family="monospace", color="#222222", annotation_clip=False)
        return ci_boxes

    specs = [
        (ax_a, "a", "staging", "Delta Macro-F1 (variant - reference)", [-0.04, 0.00, 0.05, 0.10], (-0.045, 0.125), False, 0.012),
        (ax_b, "b", "forecasting", "Delta MAE (variant - reference)", [-0.8, -0.4, 0.0], (-0.88, 0.12), False, 0.515),
        (ax_c, "c", "conversion", "Delta AUROC (variant - baseline)", [0.0, 0.2, 0.4], (-0.15, 0.46), True, 0.012),
        (ax_d, "d", "sequence", "Delta accuracy, pp (variant - reference)", [-4.0, 0.0, 4.0, 8.0], (-4.2, 10.2), False, 0.515),
    ]
    extra_texts, all_ci_boxes = [], []
    for ax, letter, fk, xlabel, xticks, xlim, is_conv, lbl_x in specs:
        sub = df[df["family"] == fk].copy()
        all_ci_boxes.extend(plot_fpanel(ax, sub, xlabel, xticks, xlim, is_conversion=is_conv))
        ax_box = ax.get_position()
        t_let = fig.text(lbl_x, ax_box.y1 + 0.020, letter, fontsize=9.5, fontweight="bold", ha="left", va="bottom", color="#000000")
        extra_texts.append(t_let)

    leg_handles = [
        Line2D([0], [0], marker="s", color="w", mfc=m.SIG_BLUE, mec=m.SIG_BLUE, markersize=5.5, label="Filled: p_Holm < 0.05 (bold p)"),
        Line2D([0], [0], marker="s", color="w", mfc="white", mec=m.NS_GRAY, markeredgewidth=1.1, markersize=5.5, label="Hollow: p_Holm >= 0.05"),
    ]
    leg = fig.legend(handles=leg_handles, loc="lower center", bbox_to_anchor=(0.50, 0.010), ncol=2, frameon=False, fontsize=7.5)
    extra_texts.extend(leg.get_texts())
    m.check_all_text_overlaps(fig, extra_texts=extra_texts, ci_boxes=all_ci_boxes)
    save_both(fig, "Fig13", tight=False)


def main():
    only = set(sys.argv[1:]) if len(sys.argv) > 1 else None
    if not only:
        if EXPORT_DIR.exists():
            shutil.rmtree(EXPORT_DIR)
        EXPORT_DIR.mkdir(parents=True)
        if PREVIEW_DIR.exists():
            shutil.rmtree(PREVIEW_DIR)
        PREVIEW_DIR.mkdir(parents=True)

    makers = {
        "Fig2": make_fig2, "Fig3": make_fig3, "Fig4": make_fig4, "Fig5": make_fig5,
        "Fig6": make_fig6, "Fig7": make_fig7, "Fig8": make_fig8, "Fig9": make_fig9,
        "Fig10": make_fig10, "Fig11": make_fig11, "Fig12": make_fig12, "Fig13": make_fig13,
    }
    for nm, fn in makers.items():
        if only is None or nm in only:
            fn()

    # Copy Fig1.png into EXPORT_DIR (unchanged pre-rendered raster) and RGB/Gray previews
    shutil.copy2(V2_FIGS / "Fig1.png", EXPORT_DIR / "Fig1.png")
    shutil.copy2(V2_FIGS / "Fig1.png", PREVIEW_DIR / "Fig1_rgb.png")
    Image.open(V2_FIGS / "Fig1.png").convert("L").save(PREVIEW_DIR / "Fig1_gray.png")

    # Sync v2_work/figures/: keep ONLY Fig1.png + Fig2.pdf..Fig13.pdf (remove duplicate PNGs)
    for p in list(V2_FIGS.iterdir()):
        if p.name != "Fig1.png":
            p.unlink()
    for n in range(2, 14):
        shutil.copy2(EXPORT_DIR / f"Fig{n}.pdf", V2_FIGS / f"Fig{n}.pdf")
    print("\nAll figures regenerated cleanly into v2_figures_export/ and synced to v2_work/figures/!")


if __name__ == "__main__":
    import json
    main()
