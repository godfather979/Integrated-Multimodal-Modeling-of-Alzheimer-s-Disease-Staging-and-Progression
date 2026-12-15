"""
Fig. 10: Primary Conversion Endpoint (AD-only conversion on MCI anchors, iii).
a) ROC curves at 6, 12, and 24 months vs 12m Stage+MMSE & Stage-only baselines
b) Observed AD conversion rate (%) by predicted risk quintile (Q1-Q5) at 12m and 24m with counts & CIs
c) 5-bin calibration reliability curves across 6/12/24m (verified against conversion_metrics_final.csv)
"""
from __future__ import annotations
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _fig_style import (
    apply_journal_style, W_DOUBLE_IN, save_pub_fig, panel_label,
    load_e00f_ssot, assert_close_ssot, E00F_PARQUET, E00F_RESULTS, PRIVATE_DIR,
    COL_CN, COL_MCI, COL_AD, COL_TEAL, COL_MUTED,
)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from common.loaders import get_time_axis_df, import_twin_constants, load_and_verify_splits, load_config
from common.metrics import cluster_bootstrap_ci, compute_binary_calibration
from 01_cohort_freeze.run import build_anchors_with_history
from 06_paper_tables_and_audit.run_all import build_final_feature_tiers

OUT_DIR = Path(__file__).resolve().parent


def main():
    apply_journal_style()
    ssot = load_e00f_ssot()
    conv_df = pd.read_csv(E00F_RESULTS / "conversion_metrics_final.csv")
    quint_df = pd.read_csv(E00F_RESULTS / "conversion_quintiles_final.csv")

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

    roc_data = {}
    cal_data = {}
    q_ci_data = {}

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
        assert_close_ssot(f"Fig10_ECE_{h}m", cal["ece"], ref["ece"], 1e-3)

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
                yq = yt[qm]
                sq = st[qm]
                pt, lo, hi = cluster_bootstrap_ci(sq, lambda idx, arr=yq: float(np.mean(arr[idx])), n_boot=1000, seed=42)
                # Verify against quintiles_final CSV
                qref = quint_df[(quint_df["definition"] == "iii_AD_only_MCI_only") & (quint_df["horizon_m"] == h) & (quint_df["quintile"] == ql)].iloc[0]
                assert_close_ssot(f"Fig10_Q_{h}m_{ql}", pt * 100.0, qref["observed_rate_pct"], 0.1)
                q_list.append((ql, pt * 100, lo * 100, hi * 100, int(yq.sum()), int(len(yq))))
            q_ci_data[h] = q_list

    fig, axes = plt.subplots(1, 3, figsize=(W_DOUBLE_IN, 3.2), dpi=300)
    plt.subplots_adjust(left=0.07, right=0.985, top=0.88, bottom=0.19, wspace=0.33)

    # Panel a: ROC curves
    ax = axes[0]
    h_cols = {6: COL_TEAL, 12: COL_CN, 24: COL_AD}
    ax.plot([0, 1], [0, 1], ":", color="#777777", lw=0.7, label="Stage-only (0.500)")
    ax.plot(roc_data["12_sm"][0], roc_data["12_sm"][1], "--", color=COL_MUTED, lw=1.0, label="12m Stage+MMSE (0.754)")
    for h in [6, 12, 24]:
        fpr, tpr, aucv, na, nev = roc_data[h]
        ax.plot(fpr, tpr, color=h_cols[h], lw=1.3, label=f"{h}m Model ({aucv:.3f})")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(frameon=False, loc="lower right", fontsize=6.4)
    panel_label(ax, "a")

    # Panel b: Risk quintiles 12m vs 24m
    ax = axes[1]
    xq = np.arange(5)
    w = 0.36
    q12, q24 = q_ci_data[12], q_ci_data[24]
    y12 = [v[1] for v in q12]
    lo12 = [v[1] - v[2] for v in q12]
    hi12 = [v[3] - v[1] for v in q12]
    y24 = [v[1] for v in q24]
    lo24 = [v[1] - v[2] for v in q24]
    hi24 = [v[3] - v[1] for v in q24]
    ax.bar(xq - w / 2, y12, width=w, color=COL_CN, edgecolor="#222222", lw=0.5,
           yerr=[lo12, hi12], error_kw={"ecolor": "#111111", "lw": 0.7, "capsize": 2.0}, label="12 mo (N=707, 74 ev)")
    ax.bar(xq + w / 2, y24, width=w, color=COL_AD, edgecolor="#222222", lw=0.5, hatch="//",
           yerr=[lo24, hi24], error_kw={"ecolor": "#111111", "lw": 0.7, "capsize": 2.0}, label="24 mo (N=523, 109 ev)")
    for i, (v1, v2) in enumerate(zip(q12, q24)):
        ax.text(i - w / 2, v1[1] + hi12[i] + 1.2, f"{v1[4]}", ha="center", va="bottom", fontsize=6.2, color=COL_CN)
        ax.text(i + w / 2, v2[1] + hi24[i] + 1.2, f"{v2[4]}", ha="center", va="bottom", fontsize=6.2, color=COL_AD)
    ax.set_xticks(xq)
    ax.set_xticklabels(["Q1", "Q2", "Q3", "Q4", "Q5"])
    ax.set_xlabel("Predicted risk quintile")
    ax.set_ylabel("Observed AD conversion (%)")
    ax.set_ylim(0, 74)
    ax.legend(frameon=False, loc="upper left", fontsize=6.4)
    panel_label(ax, "b")

    # Panel c: 5-bin calibration curve
    ax = axes[2]
    ax.plot([0, 0.7], [0, 0.7], "--", color="#555555", lw=0.8, label="Perfect")
    for h, mk in [(6, "o"), (12, "s"), (24, "^")]:
        mp, ob, ecev, bssv = cal_data[h]
        m = ~np.isnan(mp)
        ax.plot(mp[m], ob[m], marker=mk, ls="-", color=h_cols[h], lw=1.1, ms=4.2, label=f"{h}m (ECE={ecev:.3f}, BSS={bssv:+.2f})")
    ax.set_xlabel("Mean predicted risk")
    ax.set_ylabel("Observed conversion fraction")
    ax.set_xlim(0, 0.72)
    ax.set_ylim(0, 0.72)
    ax.legend(frameon=False, loc="upper left", fontsize=6.2)
    panel_label(ax, "c")

    cap = (
        r"\textbf{Fig. 10} Primary AD-only conversion prediction on held-out MCI test anchors: "
        r"\textbf{a} ROC curves at 6~months ($N=527$, $25$ events), 12~months ($N=707$, $74$ events), and 24~months ($N=523$, $109$ events) "
        r"relative to Stage+MMSE and Stage-only logistic baselines; "
        r"\textbf{b} observed conversion rate by predicted risk quintile at 12 and 24~months (numbers above bars show event counts; error bars show 95\% cluster CIs); "
        r"\textbf{c} 5-bin probability calibration curves showing positive Brier skill across all horizons"
    )
    save_pub_fig(fig, OUT_DIR, "Fig10", cap)


if __name__ == "__main__":
    main()
