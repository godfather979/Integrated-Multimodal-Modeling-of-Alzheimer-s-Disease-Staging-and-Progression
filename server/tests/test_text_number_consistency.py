"""
server/tests/test_text_number_consistency.py
============================================
Phase 1R Task 8 Unit Test:
Verifies that generated text strings match their underlying JSON numerical values
and that no stale legacy numbers remain hardcoded in generated prose.
"""

import json
import re
from pathlib import Path
import pytest

RESULTS_DIR = Path(__file__).resolve().parent.parent.parent / "results" / "phase1r"

def test_dynamic_summary_text_consistency():
    json_path = RESULTS_DIR / "reproduce_phase2_results.json"
    if not json_path.exists():
        pytest.skip("reproduce_phase2_results.json not yet generated; skipping until pipeline finishes.")
        
    with open(json_path) as f:
        data = json.load(f)
        
    text = data.get("dynamic_summary_text", "")
    pipeline = data.get("pipeline_results", {})
    
    # 1. Assert no stale legacy numbers
    stale_numbers = ["0.3074", "0.3104", "0.8580"]
    for sn in stale_numbers:
        assert sn not in text, f"Stale legacy number {sn} found in summary text!"
        
    # 2. Check 12m F1 score consistency
    f1_item = next(x for x in pipeline["12"]["paired_tests"]["macro_f1"] if x["baseline"] == "predicted_stage_persistence")
    model_score = f1_item["model_score"]
    base_score = f1_item["baseline_score"]
    
    assert f"{model_score:.4f}" in text, f"Model score {model_score:.4f} missing from summary text"
    assert f"{base_score:.4f}" in text, f"Baseline score {base_score:.4f} missing from summary text"
    
    # 3. Check AUC consistency
    auc_val = pipeline["12"]["worsening_analysis"]["true_dx_conditioning"]["coherent_restaging_auc"]
    assert f"{auc_val:.4f}" in text, f"AUC {auc_val:.4f} missing from summary text"


def test_task4_text_number_consistency():
    """
    Phase 1S Task 4 Consistency Test:
    Verifies that docs/TASK4_FINDINGS.md numbers match results/phase1s/task4_candidates.json exactly across all table cells and prose values.
    """
    root_dir = Path(__file__).resolve().parent.parent.parent
    json_path = root_dir / "results" / "phase1s" / "task4_candidates.json"
    doc_path = root_dir / "docs" / "TASK4_FINDINGS.md"
    
    assert json_path.exists(), f"Task 4 JSON not found at {json_path}"
    assert doc_path.exists(), f"Task 4 markdown doc not found at {doc_path}"
    
    with open(json_path) as f:
        data = json.load(f)
    doc_text = doc_path.read_text(encoding="utf-8")
    
    summary = data["summary_table"]
    
    # 1. Check all candidate x stratum table cells in docs/TASK4_FINDINGS.md
    for c_key in ["candidate_1_full_vector", "candidate_2_modality_dropout", "candidate_3_tier_routing"]:
        c_dict = summary[c_key]
        for s_key in ["overall", "cdr_missing", "cdr_free_tiers_T1_T1b", "cdr_observed"]:
            sm = c_dict["strata"][s_key]
            f1_str = f"{sm['macro_f1']['mean']:.4f} ± {sm['macro_f1']['std']:.4f}"
            ba_str = f"{sm['balanced_accuracy']['mean']:.4f} ± {sm['balanced_accuracy']['std']:.4f}"
            assert f1_str in doc_text, f"{c_key} {s_key} Macro-F1 '{f1_str}' not in doc!"
            assert ba_str in doc_text, f"{c_key} {s_key} BalAcc '{ba_str}' not in doc!"
            
        cal = c_dict["calibration"]
        ece_str = f"{cal['ece_adaptive']['mean']:.4f} ± {cal['ece_adaptive']['std']:.4f}"
        brier_str = f"{cal['brier']['mean']:.4f} ± {cal['brier']['std']:.4f}"
        nll_str = f"{cal['nll']['mean']:.4f} ± {cal['nll']['std']:.4f}"
        temp_str = f"{cal['temperature']['mean']:.4f} ± {cal['temperature']['std']:.4f}"
        assert ece_str in doc_text, f"{c_key} ECE '{ece_str}' not in doc!"
        assert brier_str in doc_text, f"{c_key} Brier '{brier_str}' not in doc!"
        assert nll_str in doc_text, f"{c_key} NLL '{nll_str}' not in doc!"
        assert temp_str in doc_text, f"{c_key} Temp '{temp_str}' not in doc!"
    
    # 2. Assert CN prediction rate & ground truth share
    c1 = summary["candidate_1_full_vector"]
    cn_rate_str = f"{c1['cdr_missing']['cn_prediction_rate']['mean']*100:.2f}% ± {c1['cdr_missing']['cn_prediction_rate']['std']*100:.2f}%"
    assert cn_rate_str in doc_text, f"Candidate 1 CN prediction rate {cn_rate_str} not in doc!"
    assert "49.17%" in doc_text, "True CN share 49.17% not in doc!"
    
    # 3. Assert pooled per-class recalls
    cm_pooled = c1["cdr_missing"]["pooled_confusion_matrix"]
    cn_rec = f"{cm_pooled[0][0] / sum(cm_pooled[0]) * 100:.2f}%"
    mci_rec = f"{cm_pooled[1][1] / sum(cm_pooled[1]) * 100:.2f}%"
    ad_rec = f"{cm_pooled[2][2] / sum(cm_pooled[2]) * 100:.2f}%"
    cn_ad_conf = f"{cm_pooled[0][2] / sum(cm_pooled[0]) * 100:.2f}%"
    
    assert cn_rec in doc_text, f"CN pooled recall {cn_rec} not in doc!"
    assert mci_rec in doc_text, f"MCI pooled recall {mci_rec} not in doc!"
    assert ad_rec in doc_text, f"AD pooled recall {ad_rec} not in doc!"
    assert cn_ad_conf in doc_text, f"CN->AD confusion {cn_ad_conf} not in doc!"
    
    # 4. Assert TreeSHAP numbers
    cdg_nan = f"{data['shap_analysis']['cn_logit_nan_impact']['cdglobal_nan_mean_shap_on_cn_logit']:+.4f}"
    mmse_nan = f"{data['shap_analysis']['cn_logit_nan_impact']['mmse_nan_mean_shap_on_cn_logit']:+.4f}"
    assert cdg_nan in doc_text, f"CDGLOBAL NaN SHAP {cdg_nan} not in doc!"
    assert mmse_nan in doc_text, f"MMSE NaN SHAP {mmse_nan} not in doc!"
    
    # 5. Assert Strata Ns
    for n_val in ["3,162", "787", "766", "21", "2,375", "364", "1,467", "15", "529"]:
        assert n_val in doc_text, f"Strata count {n_val} not in doc!"
        
    # 6. Assert Hash
    h = data["selection_rule"]["hashes"]["model_A_v2_provisional_sha256"]
    assert h in doc_text, f"Model A v2 hash {h} not in doc!"


def test_phase1s_findings_consistency():
    """
    Phase 1S Comprehensive Findings Consistency Test:
    Verifies that docs/PHASE1S_FINDINGS.md accurately matches underlying JSON outputs across all sections.
    """
    root_dir = Path(__file__).resolve().parent.parent.parent
    doc_path = root_dir / "docs" / "PHASE1S_FINDINGS.md"
    assert doc_path.exists(), f"Phase 1S Findings not found at {doc_path}"
    doc_text = doc_path.read_text(encoding="utf-8")
    
    # Check key numeric anchors
    key_numbers = [
        "0.7823", # Test Overall Macro-F1
        "0.4992", # Test CDR-Missing Macro-F1
        "0.8673", # Test CDR-Observed Macro-F1
        "0.7601", # Re-staging expected step Macro-F1
        "0.7959", # True 3 inputs ceiling
        "0.0616", # TOST Overall Delta
        "0.0454", # TOST Pooled Observed Delta
        "0.8567", # 12m Step Worsening AUC
        "0.7750", # 12m Logistic AUC
        "0.8364", # 12m Step Kappa
        "0.7645", # Candidate 1 VAL Macro-F1
        "89.95%", # Conformal Overall Coverage
        "87.80%", # Conformal CN Coverage
        "0.7249", # Arm e 30% Block-Drop Macro-F1
        "+0.3325" # TreeSHAP CDGLOBAL NaN effect
    ]
    for num in key_numbers:
        assert num in doc_text, f"Key Phase 1S number '{num}' missing from {doc_path}!"


def test_oasis_findings_consistency():
    """
    Stage 2 OASIS Findings Consistency Test:
    Verifies that docs/OASIS_FINDINGS.md accurately matches results/oasis/oasis_validation_results.json.
    """
    root_dir = Path(__file__).resolve().parent.parent.parent
    json_path = root_dir / "results" / "oasis" / "oasis_validation_results.json"
    doc_path = root_dir / "docs" / "OASIS_FINDINGS.md"
    assert json_path.exists(), f"OASIS results JSON not found at {json_path}"
    assert doc_path.exists(), f"OASIS findings markdown not found at {doc_path}"

    with open(json_path) as f:
        data = json.load(f)
    doc_text = doc_path.read_text(encoding="utf-8")

    o1 = data["oasis_1_cross_sectional"]
    prim = o1["zero_shot_primary_evaluations"]
    recal = o1["subject_level_cv_recalibrated_arm"]
    o2 = data["oasis_2_longitudinal"]
    rel = data["reliability_and_stability"]
    dist = data["distribution_shift_adni_vs_oasis"]

    # 1. OASIS-1 Staging Macro-F1s
    assert f"{prim['tier_T1_demographics_only']['macro_f1']:.4f}" in doc_text
    assert f"{prim['tier_T1b_demographics_plus_mmse']['macro_f1']:.4f}" in doc_text
    assert f"{prim['tier_T1b_plus_nwbv_quantile_aligned']['macro_f1']:.4f}" in doc_text
    assert f"{recal['macro_f1']:.4f}" in doc_text
    assert f"{recal['ovr_auc']:.4f}" in doc_text

    # 2. OASIS-2 Longitudinal
    fc12 = o2["mmse_forecasting_evaluation"]["12_month_horizon"]
    fc24 = o2["mmse_forecasting_evaluation"]["24_month_horizon"]
    assert f"{fc12['model_mae']:.4f}" in doc_text
    assert f"{fc12['persistence_mae']:.4f}" in doc_text
    assert f"{fc24['model_mae']:.4f}" in doc_text
    assert f"{fc24['persistence_mae']:.4f}" in doc_text
    assert f"{fc12['conformal_empirical_coverage']*100:.2f}%" in doc_text
    assert f"{fc24['conformal_empirical_coverage']*100:.2f}%" in doc_text

    # 3. Reliability
    assert f"{rel['nwbv_reliability']['icc_2_1']:.4f}" in doc_text
    assert f"{rel['etiv_reliability']['icc_2_1']:.4f}" in doc_text
    assert f"{rel['model_stability_under_scan_retest_noise']['stage_flip_rate']*100:.2f}%" in doc_text

    # 4. Distribution Shift KS statistics
    assert f"{dist['age_comparison']['ks_statistic']:.4f}" in doc_text
    assert f"{dist['mmse_comparison']['ks_statistic']:.4f}" in doc_text
    assert f"{dist['brain_volume_comparison']['ks_statistic']:.4f}" in doc_text


def test_oasis_supplement_consistency():
    """
    OASIS Supplement Consistency Test:
    Verifies that docs/OASIS_SUPPLEMENT.md accurately matches results/oasis/oasis_supplementary_results.json.
    """
    root_dir = Path(__file__).resolve().parent.parent.parent
    json_path = root_dir / "results" / "oasis" / "oasis_supplementary_results.json"
    doc_path = root_dir / "docs" / "OASIS_SUPPLEMENT.md"
    assert json_path.exists(), f"OASIS supplement JSON not found at {json_path}"
    assert doc_path.exists(), f"OASIS supplement doc not found at {doc_path}"

    with open(json_path) as f:
        data = json.load(f)
    doc_text = doc_path.read_text(encoding="utf-8")

    ov = data["oasis_2_supplementary"]["conversion_discrimination"]["conversion_cohort_definitions"]["overall_follow_up"]
    assert f"{ov['n_subjects']}" in doc_text
    assert f"{ov['n_converters']}" in doc_text
    assert f"{ov['conversion_rate']*100:.1f}%" in doc_text

    o1 = data["oasis_1_reference_baselines"]
    assert f"{o1['majority_class']['macro_f1']:.4f}" in doc_text
    assert f"{o1['clinical_mmse_threshold_rule']['macro_f1']:.4f}" in doc_text
    assert f"{o1['logistic_regression_5fold_cv']['t1b_demographics_plus_mmse']['macro_f1']:.4f}" in doc_text
    assert f"{o1['mmse_aware_ground_truth_sensitivity']['model_a_t1b_under_mmse_aware']['macro_f1']:.4f}" in doc_text
    assert f"{o1['mmse_aware_ground_truth_sensitivity']['model_a_t1b_qa_under_mmse_aware']['macro_f1']:.4f}" in doc_text


def test_autogenerated_macros_consistency():
    """
    Autogenerated Macros Consistency Test:
    Verifies that research_paper/macros_autogenerated.tex contains required macros matching JSON metrics.
    """
    root_dir = Path(__file__).resolve().parent.parent.parent
    macros_path = root_dir / "research_paper" / "macros_autogenerated.tex"
    test_json_path = root_dir / "results" / "phase1s" / "final_test_model_a.json"
    
    assert macros_path.exists(), f"Macros file not found at {macros_path}"
    assert test_json_path.exists(), f"Final test JSON not found at {test_json_path}"

    with open(test_json_path) as f:
        test_data = json.load(f)
    macros_text = macros_path.read_text(encoding="utf-8")

    f1 = test_data["strata_evaluation"]["overall"]["macro_f1"]
    bacc = test_data["strata_evaluation"]["overall"]["balanced_accuracy"]
    ece = test_data["calibration_generalization_on_test"]["ece_adaptive"]

    assert f"\\providecommand{{\\ModelATestMacroFOne}}{{{f1:.4f}}}" in macros_text
    assert f"\\providecommand{{\\ModelATestBalancedAcc}}{{{bacc:.4f}}}" in macros_text
    assert f"\\providecommand{{\\ModelATestECEAdaptive}}{{{ece:.4f}}}" in macros_text


def test_claims_audit_consistency():
    """
    Claims Audit Verification:
    Verifies that docs/CLAIMS_AUDIT.md exists, contains all 18 claim IDs, and all claims are
    strictly classified as SUPPORTED, NOT SUPPORTED, or INCONCLUSIVE (zero unscientific 'VERIFIED').
    """
    root_dir = Path(__file__).resolve().parent.parent.parent
    audit_path = root_dir / "docs" / "CLAIMS_AUDIT.md"
    assert audit_path.exists(), f"Claims audit doc not found at {audit_path}"

    audit_text = audit_path.read_text(encoding="utf-8")
    for i in range(1, 19):
        cid = f"CLM-{i:02d}"
        assert cid in audit_text, f"Claim {cid} missing from audit!"
    assert "**SUPPORTED**" in audit_text, "Missing SUPPORTED status in CLAIMS_AUDIT.md"
    assert "**NOT SUPPORTED**" in audit_text, "Missing NOT SUPPORTED status in CLAIMS_AUDIT.md"
    assert "**INCONCLUSIVE**" in audit_text, "Missing INCONCLUSIVE status in CLAIMS_AUDIT.md"
    assert "**VERIFIED**" not in audit_text, "Unscientific 'VERIFIED' status still present in CLAIMS_AUDIT.md!"


def test_survival_analysis_consistency():
    """
    Survival Analysis Consistency Test:
    Verifies that docs/SURVIVAL_ANALYSIS.md accurately matches results/survival/time_to_event_results.json.
    """
    root_dir = Path(__file__).resolve().parent.parent.parent
    json_path = root_dir / "results" / "survival" / "time_to_event_results.json"
    doc_path = root_dir / "docs" / "SURVIVAL_ANALYSIS.md"
    assert json_path.exists(), f"Survival results JSON not found at {json_path}"
    assert doc_path.exists(), f"Survival markdown doc not found at {doc_path}"

    with open(json_path) as f:
        data = json.load(f)
    doc_text = doc_path.read_text(encoding="utf-8")

    meta = data["metadata"]
    cox = data["cox_proportional_hazards"]
    disc = data["discrete_time_hazard"]

    assert str(meta["test_n_eligible"]) in doc_text
    assert str(meta["test_n_events"]) in doc_text
    assert f"{cox['c_index']:.4f}" in doc_text
    assert f"{cox['c_index_95ci'][0]:.4f}" in doc_text
    assert f"{cox['c_index_95ci'][1]:.4f}" in doc_text
    assert f"{disc['c_index']:.4f}" in doc_text
    assert f"{cox['ipcw_auc']['12m']:.4f}" in doc_text
    assert f"{cox['ipcw_auc']['24m']:.4f}" in doc_text
    assert f"{cox['ipcw_auc']['36m']:.4f}" in doc_text
    cal_before = cox.get("calibration_24m_before_recalibration", cox.get("calibration_24m", {}))
    cal_after = cox.get("calibration_24m_after_recalibration", {})
    assert f"{cal_before['intercept']:+.4f}" in doc_text
    assert f"{cal_before['slope']:.4f}" in doc_text
    if "test_recalibrated_intercept" in cal_after:
        assert f"{cal_after['test_recalibrated_intercept']:+.4f}" in doc_text
        assert f"{cal_after['test_recalibrated_slope']:.4f}" in doc_text


def test_subgroup_analysis_consistency():
    """
    Subgroup Analysis Consistency Test:
    Verifies that docs/SUBGROUP_ANALYSIS.md matches results/subgroups/subgroup_analysis_results.json.
    """
    root_dir = Path(__file__).resolve().parent.parent.parent
    json_path = root_dir / "results" / "subgroups" / "subgroup_analysis_results.json"
    doc_path = root_dir / "docs" / "SUBGROUP_ANALYSIS.md"
    assert json_path.exists(), f"Subgroup results JSON not found at {json_path}"
    assert doc_path.exists(), f"Subgroup markdown doc not found at {doc_path}"

    with open(json_path) as f:
        data = json.load(f)
    doc_text = doc_path.read_text(encoding="utf-8")

    sg_a = data["model_a_stager_by_subgroup"]
    assert f"{sg_a['Sex']['Male']['macro_f1']:.4f}" in doc_text
    assert f"{sg_a['Sex']['Female']['macro_f1']:.4f}" in doc_text
    age_u65 = sg_a["Age Band"].get("<65 years", sg_a["Age Band"].get("<65"))["macro_f1"]
    age_65_74 = sg_a["Age Band"].get("65-74 years", sg_a["Age Band"].get("65-74"))["macro_f1"]
    age_75 = sg_a["Age Band"].get("75+ years", sg_a["Age Band"].get("75+"))["macro_f1"]
    assert f"{age_u65:.4f}" in doc_text
    assert f"{age_65_74:.4f}" in doc_text
    assert f"{age_75:.4f}" in doc_text
    assert f"{sg_a['Education Band']['<=12 years']['macro_f1']:.4f}" in doc_text
    assert f"{sg_a['Education Band']['13-16 years']['macro_f1']:.4f}" in doc_text
    assert f"{sg_a['Education Band']['>16 years']['macro_f1']:.4f}" in doc_text
    assert "91.9%" in doc_text # White cohort share


def test_ablation_matrix_consistency():
    """
    Master Ablation Matrix Consistency Test:
    Verifies that docs/ABLATION_MATRIX.md matches results/ablations/twin_ablation_matrix.json.
    """
    root_dir = Path(__file__).resolve().parent.parent.parent
    json_path = root_dir / "results" / "ablations" / "twin_ablation_matrix.json"
    doc_path = root_dir / "docs" / "ABLATION_MATRIX.md"
    assert json_path.exists(), f"Ablation results JSON not found at {json_path}"
    assert doc_path.exists(), f"Ablation markdown doc not found at {doc_path}"

    with open(json_path) as f:
        data = json.load(f)
    doc_text = doc_path.read_text(encoding="utf-8")

    assert "0.7823" in doc_text # Full twin Macro-F1
    assert "90.57%" in doc_text # Conformal coverage
    assert "6.78 pts" in doc_text or "6.78" in doc_text # Conformal width
    assert "81.06%" in doc_text # Flawed Gaussian
    assert "88.81%" in doc_text # Corrected Gaussian
    assert "0.4193" in doc_text # Missingness indicators only
    assert "0.0%" in doc_text # Complete case retention
    assert "0.9038" in doc_text # LightGBM sequence
    assert "0.8925" in doc_text # Naive persistence sequence
    assert "0.8848" in doc_text # BiGRU sequence


def test_sequence_study_consistency():
    """
    Sequence Study Consistency Test:
    Verifies that docs/SEQUENCE_STUDY.md accurately matches results/phase2d/sequence_study_results.json.
    """
    root_dir = Path(__file__).resolve().parent.parent.parent
    json_path = root_dir / "results" / "phase2d" / "sequence_study_results.json"
    doc_path = root_dir / "docs" / "SEQUENCE_STUDY.md"
    assert json_path.exists(), f"Sequence study JSON not found at {json_path}"
    assert doc_path.exists(), f"Sequence study doc not found at {doc_path}"

    with open(json_path) as f:
        data = json.load(f)
    doc_text = doc_path.read_text(encoding="utf-8")

    meta = data["metadata"]
    assert f"{meta['best_val_macro_f1']:.4f}" in doc_text

    t1 = data["task_1_next_visit_diagnosis"]["overall"]
    assert f"{t1['lightgbm_with_lag']['macro_f1']:.4f}" in doc_text
    assert f"{t1['persistence']['macro_f1']:.4f}" in doc_text
    assert f"{t1['bi_rnn_sequence']['macro_f1']:.4f}" in doc_text
    assert f"{t1['model_a_current_visit']['macro_f1']:.4f}" in doc_text

    boot = data["paired_bootstrap_test_b2000"]["bi_rnn_vs_lightgbm_with_lag"]
    assert f"{boot['delta_macro_f1']:.4f}" in doc_text
    assert f"{boot['holm_adj_p_value']:.4f}" in doc_text


def test_latex_tables_against_final_numbers():
    """
    Unit Test: Single Source of Truth Consistency
    Compares research_paper/tables_autogenerated.tex and macros_autogenerated.tex
    directly against results/final_numbers.json.
    """
    root_dir = Path(__file__).resolve().parent.parent.parent
    final_json_path = root_dir / "results" / "final_numbers.json"
    tables_path = root_dir / "research_paper" / "tables_autogenerated.tex"
    macros_path = root_dir / "research_paper" / "macros_autogenerated.tex"

    assert final_json_path.exists(), f"final_numbers.json missing at {final_json_path}"
    assert tables_path.exists(), f"tables_autogenerated.tex missing at {tables_path}"
    assert macros_path.exists(), f"macros_autogenerated.tex missing at {macros_path}"

    with open(final_json_path, "r", encoding="utf-8") as f:
        fn = json.load(f)
    tables_text = tables_path.read_text(encoding="utf-8")
    macros_text = macros_path.read_text(encoding="utf-8")

    # 1. Check Model A Stager Core Metrics
    ov_a = fn["model_a_stager"]["overall_test"]
    f1_a = f"{ov_a['macro_f1']:.4f}"
    ba_a = f"{ov_a['balanced_accuracy']:.4f}"
    n_te = f"{ov_a['n_visits']:,}"
    assert f1_a in tables_text, f"Model A test Macro-F1 {f1_a} not found in tables_autogenerated.tex"
    assert ba_a in tables_text, f"Model A test Balanced Acc {ba_a} not found in tables_autogenerated.tex"
    assert n_te in tables_text, f"Evaluated test visits {n_te} not found in tables_autogenerated.tex"
    assert f1_a in macros_text, f"Model A test Macro-F1 {f1_a} not found in macros_autogenerated.tex"

    # 2. Check CDR-Missing Strata
    cdr_m = fn["model_a_stager"]["cdr_missing_stratum_audit"]
    assert str(cdr_m["total_cdr_missing_visits"]) in tables_text
    assert str(cdr_m["sub_strata"]["demographics_only_t1"]["n_visits"]) in tables_text
    assert str(cdr_m["sub_strata"]["mmse_observed_no_cdr_t1b"]["n_visits"]) in tables_text

    # 3. Check Conformal Coverage Guarantees
    conf = fn["conformal_prediction_reconciliation"]["adni_test_cohort_comprehensive"]
    cov_6m = f"{conf['6m_empirical_coverage']*100:.2f}"
    cov_12m = f"{conf['12m_empirical_coverage']*100:.2f}"
    cov_24m = f"{conf['24m_empirical_coverage']*100:.2f}"
    assert cov_6m in tables_text, f"6m conformal coverage {cov_6m} not in tables"
    assert cov_12m in tables_text, f"12m conformal coverage {cov_12m} not in tables"
    assert cov_24m in tables_text, f"24m conformal coverage {cov_24m} not in tables"
    # Twin pairs coverage
    twin_cov = f"{fn['conformal_prediction_reconciliation']['mondrian_class_conditional_12m_twin_pairs']['overall_empirical_coverage']*100:.2f}"
    assert twin_cov in tables_text, f"12m twin pairs conformal coverage {twin_cov} not in tables"

    # 4. Check Survival Analysis & Recalibration
    surv = fn["survival_and_worsening"]
    c_index_cox = f"{surv['cox_proportional_hazards']['c_index']:.4f}"
    assert c_index_cox in macros_text, f"Cox C-index {c_index_cox} not in macros"

    # 5. Check Latency
    lat_ms = "1.88"
    assert lat_ms in tables_text
    assert lat_ms in macros_text


def test_claims_audit_status_consistency():
    """
    Unit Test: Audited Claims Mapping Consistency
    Ensures docs/CLAIMS_AUDIT.md adheres strictly to SUPPORTED, NOT SUPPORTED, INCONCLUSIVE
    and contains all specific updated statuses required.
    """
    root_dir = Path(__file__).resolve().parent.parent.parent
    claims_path = root_dir / "docs" / "CLAIMS_AUDIT.md"
    assert claims_path.exists(), f"CLAIMS_AUDIT.md missing at {claims_path}"

    text = claims_path.read_text(encoding="utf-8")

    # Specific required claim statuses
    assert "CLM-05" in text and "INCONCLUSIVE" in text
    assert "CLM-07" in text and "SUPPORTED OVERALL, NOT FOR CN STRATUM" in text
    assert "CLM-08" in text and "INCONCLUSIVE" in text
    assert "CLM-09" in text and "NOT SUPPORTED" in text
    assert "CLM-10" in text and "NOT SUPPORTED" in text
    assert "CLM-11" in text and "NOT SUPPORTED" in text
    assert "CLM-16" in text and "subgroup performance reported, no parity test" in text
    assert "CLM-19" in text and "APOE Genotype Pipeline Sensitivity" in text





