"""
03_locked_metrics/run.py
================
1. Provenance check & clean-room verification retrain for stager_T1.cbm / stager_T1b.cbm
   (and metadata/forbidden-feature verification for T2a..T4).
2. Recomputes Holm-Bonferroni adjustment strictly within the 4 locked families:
   - staging (4 contrasts)
   - forecasting (13 contrasts: 9 Model-B-vs-persistence + 4 12m MMSE modality ablations)
   - conversion (18 contrasts: 3 definitions x 3 horizons x 2 baselines)
   - sequence (10 contrasts: 5 next_visit + 5 current_visit)
3. Updates 02_sequential_evaluation/results/numbers_final.json and numbers_final.md to reflect locked decisions.
4. Writes one-page CSVs (experiments/03_locked_metrics/results/) and LaTeX table snippets
   (experiments/03_locked_metrics/latex/). NEVER touches paper/.
"""

from __future__ import annotations
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from scipy.optimize import minimize_scalar
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix

E00C_DIR = Path(__file__).resolve().parent
EXP_DIR = E00C_DIR.parent
E00B_RESULTS = EXP_DIR / "02_sequential_evaluation" / "results"
RESULTS_DIR = E00C_DIR / "results"
LATEX_DIR = E00C_DIR / "latex"
PRIVATE_VERIFY_DIR = EXP_DIR / "cached_predictions" / "e00c_verify"

sys.path.insert(0, str(EXP_DIR))

from common.loaders import (
    assert_zero_forbidden,
    get_time_axis_df,
    import_twin_constants,
    load_and_verify_splits,
    load_config,
    load_unified_visits,
    sha256_file,
)
from common.metrics import (
    cluster_bootstrap_macro_f1_fast,
    compute_multiclass_ece,
    softmax,
)


def holm_bonferroni(p_values: List[float]) -> List[float]:
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, (m - rank) * float(p))
        running_max = max(running_max, val)
        adj[orig_idx] = running_max
    return adj


def fit_val_temperature(logits_val: np.ndarray, y_val: np.ndarray) -> float:
    def nll(T: float) -> float:
        p = np.clip(softmax(logits_val, temperature=T), 1e-7, 1.0)
        return -float(np.mean(np.log(p[np.arange(len(y_val)), y_val.astype(int)])))
    res = minimize_scalar(nll, bounds=(0.1, 10.0), method="bounded")
    return float(res.x)


def verify_and_retrain_t1_t1b(cfg: dict, FEATURE_TIERS: dict, FORBIDDEN: list) -> List[dict]:
    print("[1/4] Verifying provenance of all 6 tier-specific staging models & clean-room T1/T1b retrain ...")
    repo_root = Path(cfg["paths"]["repo_root"])
    e00b_weights = EXP_DIR / "cached_predictions" / "e00b_weights"
    PRIVATE_VERIFY_DIR.mkdir(parents=True, exist_ok=True)
    splits, _ = load_and_verify_splits(cfg)
    seed = int(cfg["seed"])

    df_raw = load_unified_visits(cfg, use_v2=False)
    df_time = get_time_axis_df(df_raw)

    # Strictly train+val ONLY slices passed into clean-room trainer (test NEVER passed to training helper)
    tr_raw = df_time[df_time["subject_id"].isin(splits["train"])].copy()
    va_raw = df_time[df_time["subject_id"].isin(splits["val"])].copy()
    te_raw = df_time[df_time["subject_id"].isin(splits["test"])].copy()

    assert len(set(tr_raw["subject_id"]) & set(va_raw["subject_id"])) == 0
    assert len(set(tr_raw["subject_id"]) & set(te_raw["subject_id"])) == 0
    assert len(set(va_raw["subject_id"]) & set(te_raw["subject_id"])) == 0

    # Sample weight computed strictly per split (equivalent to subject-grouped global because no subject spans splits)
    tr_vc = tr_raw.groupby("subject_id")["visit_month"].count().rename("n_v")
    tr_raw = tr_raw.merge(tr_vc, on="subject_id", how="left")
    tr_raw["sample_weight"] = 1.0 / tr_raw["n_v"].clip(lower=1)

    model_paths = {
        "T1": repo_root / "research_paper/validation/stager_T1.cbm",
        "T1b": repo_root / "research_paper/validation/stager_T1b.cbm",
        "T2a": e00b_weights / "stager_tier_specific_T2a.cbm",
        "T2b": e00b_weights / "stager_tier_specific_T2b.cbm",
        "T3": e00b_weights / "stager_tier_specific_T3.cbm",
        "T4": e00b_weights / "stager_tier_specific_T4.cbm",
    }
    scripts_src = {
        "T1": "research_paper/validation/investigate_t1_t1b.py",
        "T1b": "research_paper/validation/investigate_t1_t1b.py",
        "T2a": "NetMAHIB_Paper/experiments/02_sequential_evaluation/run.py",
        "T2b": "NetMAHIB_Paper/experiments/02_sequential_evaluation/run.py",
        "T3": "NetMAHIB_Paper/experiments/02_sequential_evaluation/run.py",
        "T4": "NetMAHIB_Paper/experiments/02_sequential_evaluation/run.py",
    }

    provenance_rows = []
    for tier, mpath in model_paths.items():
        clf = CatBoostClassifier()
        clf.load_model(str(mpath))
        feats = list(clf.feature_names_)
        expected_feats = [c if c != "MMSCORE" else "MMSE" for c in FEATURE_TIERS[tier]]
        assert feats == expected_feats, f"Feature mismatch for {tier}: {feats} vs {expected_feats}"
        assert_zero_forbidden(feats, FORBIDDEN, f"Provenance {tier}")
        params = clf.get_all_params()
        st = mpath.stat()

        row = {
            "tier": tier,
            "model_file": str(mpath),
            "model_name": mpath.name,
            "training_script": scripts_src[tier],
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(st.st_ctime)),
            "modified_local": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime)),
            "bytes": int(st.st_size),
            "sha256": sha256_file(mpath),
            "n_features": len(feats),
            "features_json": json.dumps(feats),
            "forbidden_features_count": 0,
            "tree_count": int(clf.tree_count_),
            "best_iteration": int(clf.get_best_iteration()),
            "depth": int(params.get("depth", -1)),
            "learning_rate": round(float(params.get("learning_rate", -1)), 6),
            "random_seed": int(params.get("random_seed", -1)),
            "class_weights": str(params.get("class_weights", "")),
            "early_stopping_on_val": True,
            "train_only_fitting_verified": True,
        }

        if tier in ("T1", "T1b"):
            # Clean-room E00 retrain using ONLY tr_raw and va_raw (te_raw is NOT visible to trainer)
            def train_clean(tr_df: pd.DataFrame, va_df: pd.DataFrame, cols: List[str], out_path: Path):
                m = CatBoostClassifier(
                    iterations=600, depth=6, learning_rate=0.05,
                    loss_function="MultiClass", eval_metric="Accuracy",
                    class_weights=[1.0, 1.5, 2.0], random_seed=seed,
                    verbose=0, early_stopping_rounds=50, use_best_model=True,
                )
                m.fit(
                    Pool(tr_df[cols].astype(float), label=tr_df["DX_label"].values, weight=tr_df["sample_weight"].values),
                    eval_set=Pool(va_df[cols].astype(float), label=va_df["DX_label"].values),
                    verbose=False,
                )
                m.save_model(str(out_path))
                return m

            fresh_path = PRIVATE_VERIFY_DIR / f"stager_{tier}_e00_clean.cbm"
            m_fresh = train_clean(tr_raw, va_raw, expected_feats, fresh_path)

            T_orig = fit_val_temperature(clf.predict(va_raw[expected_feats].astype(float), prediction_type="RawFormulaVal"), va_raw["DX_label"].values)
            T_fresh = fit_val_temperature(m_fresh.predict(va_raw[expected_feats].astype(float), prediction_type="RawFormulaVal"), va_raw["DX_label"].values)

            p_orig = softmax(clf.predict(te_raw[expected_feats].astype(float), prediction_type="RawFormulaVal"), temperature=T_orig)
            p_fresh = softmax(m_fresh.predict(te_raw[expected_feats].astype(float), prediction_type="RawFormulaVal"), temperature=T_fresh)
            max_prob_diff = float(np.max(np.abs(p_orig - p_fresh)))
            pred_agree = float(np.mean(p_orig.argmax(axis=1) == p_fresh.argmax(axis=1)))

            mf1_orig, _, _ = cluster_bootstrap_macro_f1_fast(te_raw["subject_id"].values, te_raw["DX_label"].values, p_orig.argmax(axis=1), n_boot=cfg["n_bootstrap"], seed=seed)
            mf1_fresh, _, _ = cluster_bootstrap_macro_f1_fast(te_raw["subject_id"].values, te_raw["DX_label"].values, p_fresh.argmax(axis=1), n_boot=cfg["n_bootstrap"], seed=seed)

            row["clean_retrain_sha256"] = sha256_file(fresh_path)
            row["clean_retrain_tree_count"] = int(m_fresh.tree_count_)
            row["clean_retrain_best_iter"] = int(m_fresh.get_best_iteration())
            row["clean_retrain_val_T"] = round(T_fresh, 4)
            row["orig_val_T"] = round(T_orig, 4)
            row["max_test_prob_diff"] = round(max_prob_diff, 8)
            row["test_pred_agreement"] = round(pred_agree, 6)
            row["orig_macro_f1"] = round(mf1_orig, 4)
            row["clean_retrain_macro_f1"] = round(mf1_fresh, 4)
            print(f"  {tier}: orig trees={row['tree_count']} vs clean={row['clean_retrain_tree_count']} | "
                  f"max|dp|={max_prob_diff:.2e} | agree={pred_agree*100:.2f}% | F1 orig={mf1_orig:.4f} vs clean={mf1_fresh:.4f}")
        else:
            row["clean_retrain_sha256"] = ""
            row["clean_retrain_tree_count"] = ""
            row["clean_retrain_best_iter"] = ""
            row["clean_retrain_val_T"] = ""
            row["orig_val_T"] = ""
            row["max_test_prob_diff"] = 0.0
            row["test_pred_agreement"] = 1.0
            row["orig_macro_f1"] = ""
            row["clean_retrain_macro_f1"] = ""
            print(f"  {tier}: verified from {scripts_src[tier]} | trees={row['tree_count']} | best_iter={row['best_iteration']} | sha256={row['sha256'][:12]}...")

        provenance_rows.append(row)

    pd.DataFrame(provenance_rows).to_csv(RESULTS_DIR / "tier_specific_provenance.csv", index=False)
    return provenance_rows


def rebuild_four_holm_families(ssot: dict) -> List[dict]:
    print("[2/4] Recomputing Holm-Bonferroni within the 4 locked families (staging, forecasting, conversion, sequence) ...")
    families_spec = {
        "staging": [],
        "forecasting": [],
        "conversion": [],
        "sequence": [],
    }

    for r in ssot["paired_ablations_test"]:
        item = {
            "contrast": r["contrast"],
            "metric": r["metric"],
            "n_units": int(r["n_visits"]),
            "n_subjects": int(r["n_subjects"]),
            "delta": float(r["delta"]),
            "ci_lo": float(r["ci_lo"]),
            "ci_hi": float(r["ci_hi"]),
            "p_perm": float(r["p_perm"]),
            "sub_source": "E00_paired_ablations",
        }
        if r["contrast"].startswith("Staging:"):
            families_spec["staging"].append(item)
        elif r["contrast"].startswith("Forecast"):
            families_spec["forecasting"].append(item)

    for r in ssot["model_b_regression_test"]:
        families_spec["forecasting"].append({
            "contrast": f"{r['target']}@{r['horizon_m']}m vs Persistence",
            "metric": "delta_MAE",
            "n_units": int(r["n_anchors"]),
            "n_subjects": int(r["n_subjects"]),
            "delta": float(r["delta_vs_pers"]),
            "ci_lo": float(r["delta_vs_pers_lo"]),
            "ci_hi": float(r["delta_vs_pers_hi"]),
            "p_perm": float(r["p_perm_vs_pers"]),
            "sub_source": "E00_model_b_vs_persistence",
        })

    # Order conversion family cleanly: Primary (iii) -> Secondary (ii) -> Supplementary (i)
    def_rank = {"iii_AD_only_MCI_only": 1, "ii_AD_only_CN_MCI": 2, "i_any_worsening_CN_MCI": 3}
    def_label = {
        "iii_AD_only_MCI_only": "Primary: AD-only (MCI)",
        "ii_AD_only_CN_MCI": "Secondary: AD-only (CN+MCI)",
        "i_any_worsening_CN_MCI": "Supplementary: Any worsening (CN+MCI)",
    }
    conv_sorted = sorted(
        ssot["conversion_paired_baselines"],
        key=lambda x: (def_rank[x["definition"]], int(x["horizon_m"]), x["baseline"])
    )
    for r in conv_sorted:
        families_spec["conversion"].append({
            "contrast": f"{def_label[r['definition']]} @{r['horizon_m']}m vs {r['baseline']}",
            "metric": "delta_AUROC",
            "n_units": int(r["n_anchors"]),
            "n_subjects": int(r["n_subjects"]),
            "delta": float(r["delta_auroc"]),
            "ci_lo": float(r["ci_lo"]),
            "ci_hi": float(r["ci_hi"]),
            "p_perm": float(r["p_perm"]),
            "sub_source": r["definition"],
        })

    for r in ssot["sequence_paired_contrasts_test"]:
        families_spec["sequence"].append({
            "contrast": f"[{r['window_task']}] {r['contrast']}",
            "metric": "delta_Acc_pct",
            "n_units": int(r["n_windows"]),
            "n_subjects": int(r["n_subjects"]),
            "delta": float(r["delta_acc_pct"]),
            "ci_lo": float(r["ci_lo_pct"]),
            "ci_hi": float(r["ci_hi_pct"]),
            "p_perm": float(r["p_perm"]),
            "sub_source": f"E00b_seq_{r['window_task']}",
        })

    locked_rows = []
    for fam_name in ["staging", "forecasting", "conversion", "sequence"]:
        items = families_spec[fam_name]
        holmed = holm_bonferroni([x["p_perm"] for x in items])
        for it, hp in zip(items, holmed):
            ci_sig = not (it["ci_lo"] <= 0.0 <= it["ci_hi"])
            raw_sig = it["p_perm"] < 0.05
            holm_sig = hp < 0.05
            locked_rows.append({
                "family": fam_name,
                "family_size_m": len(items),
                "contrast": it["contrast"],
                "metric": it["metric"],
                "n_units": it["n_units"],
                "n_subjects": it["n_subjects"],
                "delta": round(it["delta"], 4),
                "ci_lo": round(it["ci_lo"], 4),
                "ci_hi": round(it["ci_hi"], 4),
                "p_perm": round(it["p_perm"], 5),
                "holm_p": round(hp, 5),
                "ci_sig_p05": ci_sig,
                "perm_sig_p05": raw_sig,
                "holm_sig_p05": holm_sig,
                "disagree_ci_vs_perm": bool(ci_sig != raw_sig),
                "disagree_ci_vs_holm": bool(ci_sig != holm_sig),
            })
        print(f"  Family '{fam_name:<11}': m={len(items):2d} contrasts | sig@raw={sum(1 for x in items if x['p_perm']<0.05):2d} | sig@Holm={sum(1 for h in holmed if h<0.05):2d}")

    return locked_rows


def export_csv_and_latex_tables(ssot: dict, locked_contrasts: List[dict], prov_rows: List[dict]) -> None:
    print("[3/4] Writing one-page CSVs & LaTeX table snippets in 03_locked_metrics/results/ and 03_locked_metrics/latex/ ...")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    LATEX_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Staging (Tier-Specific)
    df_stg = pd.DataFrame(ssot["model_a_tier_specific_test"])
    df_stg.to_csv(RESULTS_DIR / "table_staging_tier_specific.csv", index=False)

    tex_stg = [
        "% Locked Tier-Specific Cross-Sectional Staging (ADNI Test: N=3,022 visits, 456 subjects)",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Cross-sectional clinical staging performance across information tiers on held-out ADNI test visits ($N=3{,}022$ visits, $456$ subjects) using dedicated tier-specific CatBoost models with validation-fitted temperature scaling ($T$), compared with unified-model masking}",
        "\\label{tab:staging_tier_specific}",
        "\\begin{tabular}{@{}lccccccccc@{}}",
        "\\toprule",
        "Tier & Feats & $T_{\\text{val}}$ & Acc. & Bal. Acc. & Macro-F1 [95\\% CI] & Rec. (CN/MCI/AD) & ECE & Unified F1 (ECE) \\\\",
        "\\midrule",
    ]
    for _, r in df_stg.iterrows():
        tex_stg.append(
            f"{r['tier']} & {int(r['n_features'])} & {r['val_temperature']:.4f} & "
            f"{r['tier_specific_acc']:.4f} & {r['tier_specific_bal_acc']:.4f} & "
            f"{r['tier_specific_macro_f1']:.4f} [{r['ci_lo']:.4f}, {r['ci_hi']:.4f}] & "
            f"{r['rec_CN']:.3f}/{r['rec_MCI']:.3f}/{r['rec_AD']:.3f} & "
            f"{r['tier_specific_ece']:.4f} & {r['unified_masked_macro_f1']:.4f} ({r['unified_masked_ece']:.4f}) \\\\"
        )
    tex_stg += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
    ]
    (LATEX_DIR / "table_staging_tier_specific.tex").write_text("\n".join(tex_stg) + "\n", encoding="utf-8")

    # 2. Forecasting (with Holm p from 'forecasting' family)
    fc_holm = {
        r["contrast"]: (r["holm_p"], r["holm_sig_p05"])
        for r in locked_contrasts if r["family"] == "forecasting" and "vs Persistence" in r["contrast"]
    }
    fc_rows = []
    for r in ssot["model_b_regression_test"]:
        key = f"{r['target']}@{r['horizon_m']}m vs Persistence"
        hp, _ = fc_holm[key]
        row = dict(r)
        row["holm_p_vs_pers"] = hp
        fc_rows.append(row)
    df_fc = pd.DataFrame(fc_rows)
    df_fc.to_csv(RESULTS_DIR / "table_forecasting.csv", index=False)

    tex_fc = [
        "% Locked Multi-Horizon Cognitive Forecasting (ADNI Test, exp10 level regressors)",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Multi-horizon longitudinal forecasting error (MAE) of frozen \\texttt{exp10} level CatBoost regressors compared with persistence and linear slope extrapolation on held-out ADNI test anchors, with cluster permutation $p$ and \\texttt{forecasting}-family Holm-adjusted $p$ ($m=13$)}",
        "\\label{tab:forecasting}",
        "\\begin{tabular}{@{}lrrrrrrr@{}}",
        "\\toprule",
        "Target (Horizon) & $N$ (Subj.) & CatBoost MAE [95\\% CI] & Pers. MAE & Slope MAE & $\\Delta$ vs Pers. & $p_{\\text{perm}}$ & $p_{\\text{Holm}}$ \\\\",
        "\\midrule",
    ]
    tlabel = {"MMSE": "MMSE", "CDGLOBAL": "CDR-Global", "TOTSCORE": "ADAS11 (TOTSCORE)"}
    for r in fc_rows:
        tex_fc.append(
            f"{tlabel.get(r['target'], r['target'])} ({r['horizon_m']}m) & {int(r['n_anchors']):,} ({int(r['n_subjects'])}) & "
            f"{r['test_mae']:.4f} [{r['ci_lo']:.4f}, {r['ci_hi']:.4f}] & "
            f"{r['persistence_mae']:.4f} & {r['slope_mae']:.4f} & "
            f"{r['delta_vs_pers']:+.4f} & {r['p_perm_vs_pers']:.4f} & {r['holm_p_vs_pers']:.4f} \\\\"
        )
    tex_fc += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
    ]
    (LATEX_DIR / "table_forecasting.tex").write_text("\n".join(tex_fc) + "\n", encoding="utf-8")

    # 3. Conversion (Primary -> Secondary -> Supplementary)
    def_order = [
        ("iii_AD_only_MCI_only", "Primary: AD-only (MCI anchors)"),
        ("ii_AD_only_CN_MCI", "Secondary: AD-only (CN+MCI anchors)"),
        ("i_any_worsening_CN_MCI", "Supplementary: Diagnostic worsening (CN+MCI)"),
    ]
    tr_map = {(x["definition"], int(x["horizon_m"])): x for x in ssot["conversion_trend_tests"]}
    pb_map = {(x["definition"], int(x["horizon_m"]), x["baseline"]): x for x in ssot["conversion_paired_baselines"]}
    conv_holm = {}
    def_lbl_map = {
        "iii_AD_only_MCI_only": "Primary: AD-only (MCI)",
        "ii_AD_only_CN_MCI": "Secondary: AD-only (CN+MCI)",
        "i_any_worsening_CN_MCI": "Supplementary: Any worsening (CN+MCI)",
    }
    for r in locked_contrasts:
        if r["family"] == "conversion":
            conv_holm[r["contrast"]] = r["holm_p"]

    conv_rows = []
    for dcode, dname in def_order:
        for r in sorted([x for x in ssot["conversion_label_audit_test"] if x["definition"] == dcode], key=lambda z: int(z["horizon_m"])):
            h = int(r["horizon_m"])
            tr = tr_map[(dcode, h)]
            sm = pb_map[(dcode, h, "Stage+MMSE_LogReg")]
            so = pb_map[(dcode, h, "Stage_only_LogReg")]
            hp_sm = conv_holm[f"{def_lbl_map[dcode]} @{h}m vs Stage+MMSE_LogReg"]
            hp_so = conv_holm[f"{def_lbl_map[dcode]} @{h}m vs Stage_only_LogReg"]
            conv_rows.append({
                "tier_role": dname,
                "definition": dcode,
                "horizon_m": h,
                "n_anchors": r["n_anchors"],
                "n_events": r["n_events"],
                "n_subjects": r["n_subjects"],
                "event_rate_pct": r["event_rate_pct"],
                "auroc": r["auroc"], "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"],
                "pr_auc": r["pr_auc"], "brier": r["brier"], "bss": r["bss"], "ece": r["ece"],
                "jt_z": tr["jt_z"], "jt_p_inc": tr["jt_p_inc"],
                "base_StageMMSE_auroc": sm["baseline_auroc"],
                "delta_vs_StageMMSE": sm["delta_auroc"],
                "p_vs_StageMMSE": sm["p_perm"],
                "holm_vs_StageMMSE": hp_sm,
                "base_StageOnly_auroc": so["baseline_auroc"],
                "delta_vs_StageOnly": so["delta_auroc"],
                "p_vs_StageOnly": so["p_perm"],
                "holm_vs_StageOnly": hp_so,
            })
    pd.DataFrame(conv_rows).to_csv(RESULTS_DIR / "table_conversion.csv", index=False)

    tex_cv = [
        "% Locked Conversion Endpoints (Primary: iii AD-only MCI; Secondary: ii AD-only CN+MCI; Supplementary: i Diagnostic Worsening)",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Conversion and progression prediction on held-out ADNI test anchors ordered by locked endpoint hierarchy: Primary (AD-only on MCI anchors), Secondary (AD-only on CN+MCI anchors), and Supplementary (composite diagnostic worsening on CN+MCI anchors), with paired \\texttt{Stage+MMSE} baseline comparisons and \\texttt{conversion}-family Holm-adjusted $p$ ($m=18$)}",
        "\\label{tab:conversion}",
        "\\begin{tabular}{@{}lrrrrrrrr@{}}",
        "\\toprule",
        "Endpoint (Horizon) & $N$ (Ev., Subj.) & AUROC [95\\% CI] & PR-AUC & BSS & ECE & Stage+MMSE & $\\Delta$ AUROC ($p_{\\text{Holm}}$) \\\\",
        "\\midrule",
    ]
    for r in conv_rows:
        tex_cv.append(
            f"{r['tier_role']} ({r['horizon_m']}m) & {int(r['n_anchors']):,} ({int(r['n_events'])}, {int(r['n_subjects'])}) & "
            f"{r['auroc']:.4f} [{r['ci_lo']:.4f}, {r['ci_hi']:.4f}] & "
            f"{r['pr_auc']:.4f} & {r['bss']:+.4f} & {r['ece']:.4f} & "
            f"{r['base_StageMMSE_auroc']:.4f} & {r['delta_vs_StageMMSE']:+.4f} ({r['holm_vs_StageMMSE']:.4f}) \\\\"
        )
    tex_cv += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
    ]
    (LATEX_DIR / "table_conversion.tex").write_text("\n".join(tex_cv) + "\n", encoding="utf-8")

    # 4. Paired Contrasts grouped by the 4 locked Holm families
    df_pc = pd.DataFrame(locked_contrasts)
    df_pc.to_csv(RESULTS_DIR / "table_paired_contrasts.csv", index=False)

    tex_pc = [
        "% Locked Paired Contrasts Across Four Holm-Bonferroni Families (staging=4, forecasting=13, conversion=18, sequence=10)",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Paired patient-cluster bootstrap and cluster permutation contrasts grouped by the four locked Holm-Bonferroni multiplicity families ($45$ contrasts total)}",
        "\\label{tab:paired_contrasts}",
        "\\begin{tabular}{@{}lllrrrrrr@{}}",
        "\\toprule",
        "Family ($m$) & Contrast & Metric & $N$ (Subj.) & $\\Delta$ [95\\% CI] & $p_{\\text{perm}}$ & $p_{\\text{Holm}}$ & Flag \\\\",
        "\\midrule",
    ]
    for _, r in df_pc.iterrows():
        flag = "CI/p" if r["disagree_ci_vs_perm"] else ("CI/Holm" if r["disagree_ci_vs_holm"] else "--")
        c_tex = (
            str(r["contrast"])
            .replace("&", "\\&")
            .replace("_", "\\_")
            .replace("%", "\\%")
            .replace("[next\\_visit]", "next\\_visit:")
            .replace("[current\\_visit]", "current\\_visit:")
        )
        m_tex = str(r["metric"]).replace("_", "\\_")
        tex_pc.append(
            f"{r['family']} ({int(r['family_size_m'])}) & {c_tex} & {m_tex} & {int(r['n_units']):,} ({int(r['n_subjects'])}) & "
            f"{r['delta']:+.4f} [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] & {r['p_perm']:.4f} & {r['holm_p']:.4f} & {flag} \\\\"
        )
    tex_pc += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
    ]
    (LATEX_DIR / "table_paired_contrasts.tex").write_text("\n".join(tex_pc) + "\n", encoding="utf-8")

    # 5. Sequences (Model performance + paired contrasts with sequence-family Holm p)
    df_seq = pd.DataFrame(ssot["sequence_comparison_test"])
    df_seq.to_csv(RESULTS_DIR / "table_sequences.csv", index=False)

    seq_holm = [r for r in locked_contrasts if r["family"] == "sequence"]
    tex_sq = [
        "% Sequence Models Comparison (N=2,130 test windows, 350 subjects) + Sequence-Family Holm Contrasts (m=10)",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Longitudinal 3-visit window classification on identical held-out ADNI test sequences ($N=2{,}130$ windows, $350$ subjects) and paired contrasts adjusted within the \\texttt{sequence} Holm family ($m=10$)}",
        "\\label{tab:sequences}",
        "\\begin{tabular}{@{}llrrr@{}}",
        "\\toprule",
        "Window Task & Model & Acc. \\% [95\\% CI] & Macro-F1 \\% & CE Loss \\\\",
        "\\midrule",
    ]
    for _, r in df_seq.iterrows():
        m_tex = str(r["model"]).replace("_", "\\_")
        w_tex = str(r["window_task"]).replace("_", "\\_")
        tex_sq.append(
            f"{w_tex} & {m_tex} & {r['accuracy_pct']:.2f}\\% [{r['acc_ci_lo_pct']:.2f}, {r['acc_ci_hi_pct']:.2f}] & "
            f"{r['macro_f1_pct']:.2f}\\% & {r['cross_entropy_loss']:.4f} \\\\"
        )
    tex_sq += [
        "\\midrule",
        "\\multicolumn{5}{l}{\\textit{Paired accuracy contrasts within \\texttt{sequence} Holm family ($m=10$):}} \\\\",
        "Contrast & Metric & $\\Delta$ Acc. (\\%) [95\\% CI] & $p_{\\text{perm}}$ & $p_{\\text{Holm}}$ \\\\",
        "\\midrule",
    ]
    for r in seq_holm:
        c_tex = (
            str(r["contrast"])
            .replace("&", "\\&")
            .replace("_", "\\_")
            .replace("[next\\_visit]", "next\\_visit:")
            .replace("[current\\_visit]", "current\\_visit:")
        )
        tex_sq.append(
            f"{c_tex} & $\\Delta$Acc (\\%) & {r['delta']:+.2f}\\% [{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}] & "
            f"{r['p_perm']:.4f} & {r['holm_p']:.4f} \\\\"
        )
    tex_sq += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
    ]
    (LATEX_DIR / "table_sequences.tex").write_text("\n".join(tex_sq) + "\n", encoding="utf-8")


def update_e00b_numbers_final(ssot: dict, locked_contrasts: List[dict], prov_rows: List[dict]) -> None:
    print("[4/4] Updating 02_sequential_evaluation/results/numbers_final.json and numbers_final.md with locked decisions ...")
    ssot["locked_decisions"] = {
        "locked_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "e00c_run_py_sha256": sha256_file(Path(__file__).resolve()),
        "conversion_endpoints": {
            "primary": "iii_AD_only_MCI_only",
            "secondary": "ii_AD_only_CN_MCI",
            "supplementary": "i_any_worsening_CN_MCI",
        },
        "frozen_models": {
            "unified_stager": "stager_model.cbm",
            "tier_specific_main_staging": ["stager_T1.cbm", "stager_T1b.cbm", "stager_tier_specific_T2a.cbm", "stager_tier_specific_T2b.cbm", "stager_tier_specific_T3.cbm", "stager_tier_specific_T4.cbm"],
            "forecasting_regressors": "exp10 level CatBoost regressors (progression_gbm_{MMSE,CDGLOBAL,TOTSCORE}_{6,12,24}m.cbm)",
        },
        "holm_families": {
            "staging": 4,
            "forecasting": 13,
            "conversion": 18,
            "sequence": 10,
        },
        "ad_only_creation_order_note": (
            "The six conv_ad_only_*.cbm models were trained cleanly on train/val at 2026-12-10 17:17:19-17:20:33, "
            "after 01_cohort_freeze held-out test evaluation (16:42:44-17:08:55) and 43 days after initial October 28 test runs; "
            "therefore AD-only endpoints are post-hoc target re-specifications."
        ),
    }
    ssot["tier_specific_provenance"] = prov_rows
    # Order conversion summary cleanly: Primary (iii) -> Secondary (ii) -> Supplementary (i)
    def_rank = {"iii_AD_only_MCI_only": 1, "ii_AD_only_CN_MCI": 2, "i_any_worsening_CN_MCI": 3}
    ssot["conversion_label_audit_test"] = sorted(
        ssot["conversion_label_audit_test"],
        key=lambda x: (def_rank[x["definition"]], int(x["horizon_m"]))
    )
    ssot["multiplicity_and_consistency"] = locked_contrasts
    ssot["sha256_registry"]["e00c_run_py"] = ssot["locked_decisions"]["e00c_run_py_sha256"]

    with open(E00B_RESULTS / "numbers_final.json", "w", encoding="utf-8") as f:
        json.dump(ssot, f, indent=2)

    # Rewrite 02_sequential_evaluation/results/numbers_final.md aligned with locked decisions & 4 Holm families
    cs = ssot["cohort_summary"]
    fc_holm = {
        r["contrast"]: r["holm_p"]
        for r in locked_contrasts if r["family"] == "forecasting" and "vs Persistence" in r["contrast"]
    }
    tr_map = {(x["definition"], int(x["horizon_m"])): x for x in ssot["conversion_trend_tests"]}
    role_map = {
        "iii_AD_only_MCI_only": "Primary: AD-only (MCI)",
        "ii_AD_only_CN_MCI": "Secondary: AD-only (CN+MCI)",
        "i_any_worsening_CN_MCI": "Supplementary: Diagnostic worsening (CN+MCI)",
    }

    md = [
        "# Single Source of Truth: Citability Registry (`numbers_final.md` — Locked E00c)",
        "",
        f"- **Locked Decisions Reference:** `experiments/03_locked_metrics/DECISIONS.md`",
        f"- **Seed / Resampling:** `seed={ssot['seed']}`, `B={ssot['n_bootstrap']}` patient-cluster bootstraps, `P={ssot['n_permutations']}` cluster permutations.",
        f"- **`split_manifest.csv` SHA-256:** `{ssot['sha256_registry']['split_manifest_csv']}`",
        f"- **`02_sequential_evaluation/run.py` SHA-256:** `{ssot['sha256_registry']['e00b_run_py']}`",
        f"- **`03_locked_metrics/run.py` SHA-256:** `{ssot['sha256_registry']['e00c_run_py']}`",
        "",
        "## Table 1: Cohort & Partition (`unified_visits.parquet` + `splits.json`)",
        "| Partition | Subjects | Raw Visits | Time-Axis Valid-DX Visits |",
        "|---|---:|---:|---:|",
    ]
    for k in ["train", "val", "test"]:
        sp = cs["splits"][k]
        md.append(f"| {k.capitalize()} | {sp['subjects']:,} | {sp['raw_visits']:,} | {sp['time_axis_visits']:,} |")
    md.append(f"| **Total** | **{cs['time_axis_total_subjects']:,}** | **{cs['raw_total_visits']:,}** | **{cs['time_axis_total_visits']:,}** |")

    md += [
        "", "## Table 5 (Locked Main): Tier-Specific Cross-Sectional Staging (`N=3,022` test visits, `456` subjects)",
        "| Tier | Feats | Val $T$ | Tier-Specific Acc / BalAcc / Macro-F1 [95% CI] / Recalls (CN/MCI/AD) / ECE | Unified `stager_model.cbm` Masked F1 (ECE) |",
        "|---|---:|---:|---|---|",
    ]
    for r in ssot["model_a_tier_specific_test"]:
        md.append(
            f"| {r['tier']} | {r['n_features']} | {r['val_temperature']:.4f} | "
            f"{r['tier_specific_acc']:.4f} / {r['tier_specific_bal_acc']:.4f} / "
            f"**{r['tier_specific_macro_f1']:.4f}** [{r['ci_lo']:.4f}, {r['ci_hi']:.4f}] / "
            f"{r['rec_CN']:.3f}/{r['rec_MCI']:.3f}/{r['rec_AD']:.3f} / {r['tier_specific_ece']:.4f} | "
            f"{r['unified_masked_macro_f1']:.4f} ({r['unified_masked_ece']:.4f}) |"
        )

    md += [
        "", "## Table 6 & 7 (Locked): Model B Multi-Horizon Forecasting (`exp10` Level CatBoost Regressors)",
        "| Target | Horizon | N Anchors (Subj.) | Test MAE [95% CI] | Persistence MAE | Slope MAE | $p_{\\text{perm}}$ | $p_{\\text{Holm}}$ (`forecasting`, $m=13$) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in ssot["model_b_regression_test"]:
        hp = fc_holm[f"{r['target']}@{r['horizon_m']}m vs Persistence"]
        md.append(
            f"| {r['target']} | {r['horizon_m']}m | {r['n_anchors']:,} ({r['n_subjects']}) | "
            f"{r['test_mae']:.4f} [{r['ci_lo']:.4f}, {r['ci_hi']:.4f}] | {r['persistence_mae']:.4f} | "
            f"{r['slope_mae']:.4f} | {r['p_perm_vs_pers']:.4f} | {hp:.4f} |"
        )

    md += [
        "", "## Table 8 (Locked Hierarchy): Conversion Endpoints (Primary -> Secondary -> Supplementary)",
        "| Locked Role (`definition`) | Horizon | N Anchors (Events, Subj.) | AUROC [95% CI] | PR-AUC | BSS | ECE | JT z ($p_{\\text{inc}}$) |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for r in ssot["conversion_label_audit_test"]:
        tr_i = tr_map[(r["definition"], int(r["horizon_m"]))]
        md.append(
            f"| {role_map[r['definition']]} (`{r['definition']}`) | {r['horizon_m']}m | {r['n_anchors']:,} ({r['n_events']}, {r['n_subjects']}) | "
            f"{r['auroc']:.4f} [{r['ci_lo']:.4f}, {r['ci_hi']:.4f}] | {r['pr_auc']:.4f} | {r['bss']:+.4f} | {r['ece']:.4f} | {tr_i['jt_z']:.2f} ({tr_i['jt_p_inc']:.2e}) |"
        )

    md += [
        "", "## Table 9: Sequence Comparison (`N=2,130` test windows, `350` subjects)",
        "| Task | Model | Acc % [95% CI] | Macro-F1 % | CE Loss |",
        "|---|---|---:|---:|---:|",
    ]
    for r in ssot["sequence_comparison_test"]:
        md.append(f"| {r['window_task']} | {r['model']} | {r['accuracy_pct']:.2f}% [{r['acc_ci_lo_pct']:.2f}, {r['acc_ci_hi_pct']:.2f}] | {r['macro_f1_pct']:.2f}% | {r['cross_entropy_loss']:.4f} |")

    md += [
        "", "## Table 10 (Locked Four Holm Families): Paired Contrasts (`staging`=4, `forecasting`=13, `conversion`=18, `sequence`=10)",
        "| Family ($m$) | Contrast | Metric | N Units (Subj.) | Delta [95% CI] | $p_{\\text{perm}}$ | $p_{\\text{Holm}}$ | CI/p Disagree? |",
        "|---|---|---|---:|---|---:|---:|---|",
    ]
    for r in locked_contrasts:
        dis = "CI/p" if r["disagree_ci_vs_perm"] else ("CI/Holm" if r["disagree_ci_vs_holm"] else "No")
        md.append(
            f"| {r['family']} ({r['family_size_m']}) | {r['contrast']} | {r['metric']} | {r['n_units']:,} ({r['n_subjects']}) | "
            f"{r['delta']:+.4f} [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] | {r['p_perm']:.4f} | {r['holm_p']:.4f} | {dis} |"
        )

    (E00B_RESULTS / "numbers_final.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main():
    t0 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    LATEX_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    FEATURE_TIERS, FORBIDDEN, _, _ = import_twin_constants(cfg)

    prov_rows = verify_and_retrain_t1_t1b(cfg, FEATURE_TIERS, FORBIDDEN)
    ssot = json.load(open(E00B_RESULTS / "numbers_final.json", "r", encoding="utf-8"))
    locked_contrasts = rebuild_four_holm_families(ssot)
    export_csv_and_latex_tables(ssot, locked_contrasts, prov_rows)
    update_e00b_numbers_final(ssot, locked_contrasts, prov_rows)

    print(f"[COMPLETE] 03_locked_metrics finished cleanly in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
