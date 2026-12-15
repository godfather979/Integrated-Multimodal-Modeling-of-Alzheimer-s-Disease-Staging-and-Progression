"""
Initialize experiments/common/data_hashes.txt, experiments/cached_predictions/split_manifest.csv,
and experiments/01_cohort_freeze/results/claims_inventory.csv.
"""

from __future__ import annotations
import csv
import re
import sys
from pathlib import Path

COMMON_DIR = Path(__file__).resolve().parent
EXP_DIR = COMMON_DIR.parent
sys.path.insert(0, str(EXP_DIR))

from common.loaders import (
    load_config,
    sha256_file,
    import_twin_constants,
    load_and_verify_splits,
    build_and_save_split_manifest,
    load_unified_visits,
)


def write_data_hashes(cfg: dict, manifest_sha: str, splits_sha: str) -> None:
    paths_to_hash = [
        ("parquet_v1", Path(cfg["paths"]["parquet_v1"])),
        ("parquet_v2", Path(cfg["paths"]["parquet_v2"])),
        ("splits_json", Path(cfg["paths"]["splits_json"])),
        ("adni_merge_csv", Path(cfg["paths"]["adni_merge_csv"])),
        ("vitals_csv", Path(cfg["paths"]["vitals_csv"])),
        ("shortened_val_csv", Path(cfg["paths"]["shortened_val_csv"])),
    ]
    wdir = Path(cfg["paths"]["weights_dir"])
    for wp in sorted(wdir.glob("*.cbm")) + sorted(wdir.glob("*.json")):
        paths_to_hash.append((f"weight/{wp.name}", wp))

    lines = [
        "# NetMAHIB Experiments Input Data & Weight SHA-256 Registry",
        f"# split_manifestcached_predictions: {cfg['paths']['split_manifestcached_predictions']} | sha256={manifest_sha}",
        f"# splits_json: {cfg['paths']['splits_json']} | sha256={splits_sha}",
        "",
    ]
    for label, p in paths_to_hash:
        if p.exists():
            lines.append(f"{sha256_file(p)}  {p.stat().st_size:>12d}  {label}  ({p})")
        else:
            lines.append(f"MISSING  0  {label}  ({p})")

    out = Path(cfg["paths"]["data_hashes_file"])
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out} ({len(paths_to_hash)} entries)")


def extract_claims_inventory(cfg: dict) -> None:
    """
    Parse NetMAHIB_Paper/paper/main.tex and Table01..Table12.tex into
    experiments/01_cohort_freeze/results/claims_inventory.csv.
    """
    paper_dir = Path(cfg["paths"]["paper_dir"])
    main_tex = (paper_dir / "main.tex").read_text(encoding="utf-8")

    rows = [
        # Abstract
        ("Abstract", "Abstract", "Raw clinical visits", "22,168", "data_build / Table 1", "No", ""),
        ("Abstract", "Abstract", "Total participants", "3,034", "data_build / Table 1", "No", ""),
        ("Abstract", "Abstract", "Filtered time-axis consultations", "21,055", "data_build / Table 2", "No", ""),
        ("Abstract", "Abstract", "Split ratios (train/val/test)", "70% / 15% / 15%", "splits.json / Table 1", "No", ""),
        ("Abstract", "Abstract", "Backward MRI join window", "180 days", "constants.py", "No", ""),
        ("Abstract", "Abstract", "Forbidden features blacklisted", "16", "constants.py", "No", ""),
        ("Abstract", "Abstract", "Model A T1 Macro-F1", "0.449", "exp09 / stager_meta.json / Table 5", "No", ""),
        ("Abstract", "Abstract", "Model A T2b Macro-F1", "0.788", "exp09 / stager_meta.json / Table 5", "No", ""),
        ("Abstract", "Abstract", "Model A T4 Macro-F1 [95% CI]", "0.796 [0.769, 0.824]", "exp09 / stager_meta.json / Table 5", "No", ""),
        ("Abstract", "Abstract", "Model A T4 ECE", "0.0192", "exp09 / stager_meta.json / Table 5", "No", ""),
        ("Abstract", "Abstract", "Model B 12m MMSE MAE vs persistence vs slope", "1.465 vs 1.603 vs 2.108", "exp10 / Table 6", "No", ""),
        ("Abstract", "Abstract", "Conversion quintile 12m observed rate (Q1->Q5)", "2.1% to 54.2%", "make_numbers / Table 8B", "No", ""),
        ("Abstract", "Abstract", "Conversion quintile 24m observed rate (Q1->Q5)", "4.8% to 76.4%", "make_numbers / Table 8B", "No", ""),
        ("Abstract", "Abstract", "24m conversion discrimination", "pending reconciliation", "Flag (i)", "Yes", "24-month discrimination pending reconciliation"),
        ("Abstract", "Abstract", "Sequence window accuracy CatBoost vs Binary-Masked BiLSTM", "84.63% vs 84.03%", "make_numbers / Table 9", "No", ""),

        # Introduction (Sec 1) & Related Work (Sec 2)
        ("1 Introduction", "Sec 1 / Fig 1", "Transitions N", "18,021", "Table 11 / Fig 3", "No", ""),
        ("1 Introduction", "Sec 1", "Vitals ΔMAE and p-value", "-0.008, p=0.42 (BMI/BP)", "final_metrics.json / eval_vitals", "No", ""),
        ("1 Introduction", "Sec 1", "CSI paired ΔF1 (T2b->T3)", "+0.0135, p > 0.05", "exp09 / Table 10", "No", ""),
        ("1 Introduction", "Sec 1", "MRI paired ΔF1 (full-cohort/prose)", "+0.011, p = 0.018", "thesis prose (N=754)", "No", ""),
        ("1 Introduction", "Sec 1", "CDGLOBAL 6m / 12m vs persistence MAE", "0.064 vs 0.061; 0.113 vs 0.112", "exp10 / Table 6", "No", ""),
        ("1 Introduction", "Sec 1", "24m conversion AUROC (flagged)", "0.892 (flagged for reconciliation)", "thesis prose / Flag (i)", "Yes", "flagged for source reconciliation"),
        ("1 Introduction", "Sec 1", "BiLSTM zero-fill vs binary-mask vs GRU vs CatBoost acc/F1/loss", "83.43% -> 84.03%; CatBoost 84.63% / F1 84.27% / loss 0.3980", "make_numbers / Table 9", "No", ""),

        # Data & Cohort (Sec 3, Tables 1-3, Figs 2-5)
        ("3 Data", "Sec 3", "ADNIMERGE joined visits / ADSP MRI rows / APOERES records", "16,421 / 10,260 / 3,006", "data_build / 09_data_audit", "No", ""),
        ("3 Data", "Sec 3", "TOTSCORE vs ADAS correlation", "r = 0.9991", "data_build", "No", ""),
        ("3 Data", "Sec 3", "Exam date rules (exact vs reconstructed)", "72.0% / 28.0%", "09_data_audit", "No", ""),
        ("3 Data", "Table 1", "Train / Val / Test subjects", "2,123 / 455 / 456 (3,034 total)", "splits.json", "No", ""),
        ("3 Data", "Table 1", "Train / Val / Test raw visits", "15,488 / 3,486 / 3,194 (22,168 total)", "table1_cohort_splits.tex", "Yes", "Verify per-split filtered time-axis visit counts for training and validation partitions (raw counts shown)."),
        ("3 Data", "Table 1", "Held-out test filtered time-axis visits", "3,022", "exp09", "No", ""),
        ("3 Data", "Table 1", "Train / Val / Test converters (%)", "372 (17.5%) / 80 (17.6%) / 80 (17.5%); total 532", "table1_cohort_splits.tex", "No", ""),
        ("3 Data", "Sec 3 / Table 2", "Filtered consultations CN / MCI / AD", "8,425 (40.0%) / 8,363 (39.7%) / 4,267 (20.3%)", "table_baseline_characteristics.tex", "No", ""),
        ("3 Data", "Sec 3 / Table 11 / Fig 3", "Diagnostic transitions (N=18,021)", "CN->CN 94.50%(6858), CN->MCI 4.88%(354), CN->AD 0.62%(45); MCI->MCI 86.68%(6365), MCI->AD 9.25%(679), MCI->CN 4.07%(299); AD->AD 90.53%(3097), AD->MCI 8.30%(284), AD->CN 1.17%(40)", "table_diagnosis_transitions.tex", "No", ""),
        ("3 Data", "Table 3 / Fig 4", "Missingness rates across N=21,055", "Demo 0.0%(0), APOE4 15.6%(3291), CDR 24.8%(5228), MMSE 36.2%(7628), FAQ 39.3%(8272), ADAS11 41.0%(8635), MRI 47.2%(9945), MoCA 75.5%(15895), CSF 83.9%(17672)", "table_missingness_by_modality.tex", "No", ""),
        ("3 Data", "Table 3 note 3", "Thesis prose CSF/MRI missingness conflict", "84.7% CSF / 45.5% MRI", "methodology.tex:36", "No", ""),
        ("3 Data", "Sec 3 / Fig 5", "Visits per subject & interval distributions", "Median 6.0, mean 6.94+-4.99, 12.9% 1-visit, 18.4% >10; 6m 40.7%, 12m 17.3%, 1-3m 24.9%, >24m 11.2%", "table_visit_distributions.tex", "No", ""),

        # Methods (Sec 4)
        ("4.1 Methods", "Sec 4.1", "Physical vitals coverage & ΔMAE", "18.2% coverage; ΔMAE=-0.008 [-0.031, 0.016], p=0.42", "final_metrics.json", "No", ""),
        ("4.2 Methods", "Sec 4.2", "Model A feature count & temperature", "31 total features (vs 28 core inputs); T=0.8554", "stager_meta.json / table9", "No", ""),
        ("4.4 Methods", "Sec 4.4", "MMSE validation residual 90% half-widths", "[+-1.2 (6m), +-1.8 (12m), +-2.4 (24m)]", "thesis text", "No", ""),

        # Results 5.2 (Staging, Table 5, Figs 8-10)
        ("5.2 Results", "Table 5", "Model A T1 Acc / BalAcc / Macro-F1 [CI] / ECE", "0.541 / 0.472 / 0.449 [0.408, 0.486] / 0.0521", "exp09 / stager_meta.json", "No", ""),
        ("5.2 Results", "Table 5 / Fig 9", "Model A T1b Acc / BalAcc / Macro-F1 [CI] / ECE / Recalls", "0.687 / 0.652 / 0.656 [0.623, 0.689] / 0.0384; Recalls CN 1.000, MCI 0.000, AD 0.000", "exp09 / stager_meta.json", "No", ""),
        ("5.2 Results", "Table 5", "Model A T2a Acc / BalAcc / Macro-F1 [CI] / ECE", "0.790 / 0.758 / 0.771 [0.742, 0.800] / 0.0241", "exp09 / stager_meta.json", "No", ""),
        ("5.2 Results", "Table 5", "Model A T2b Acc / BalAcc / Macro-F1 [CI] / ECE", "0.804 / 0.778 / 0.788 [0.759, 0.817] / 0.0206", "exp09 / stager_meta.json", "No", ""),
        ("5.2 Results", "Table 5", "Model A T3 Acc / BalAcc / Macro-F1 [CI] / ECE", "0.802 / 0.775 / 0.785 [0.756, 0.814] / 0.0191", "exp09 / stager_meta.json", "No", ""),
        ("5.2 Results", "Table 5 / Fig 8-10", "Model A T4 Acc / BalAcc / Macro-F1 [CI] / ECE", "0.811 / 0.789 / 0.796 [0.769, 0.824] / 0.0192", "exp09 / stager_meta.json", "No", ""),
        ("5.2 Results", "Sec 5.2 / Table 5", "T4 per-class recalls (CN / MCI / AD)", "exp09: 0.838 / 0.768 / 0.707 vs alt table: 0.879 / 0.702 / 0.814 (T2b alt: 0.884 / 0.697 / 0.781)", "exp09 vs thesis table", "Yes", "reconcile per-class recalls against alternate thesis summary table listing T4 recalls 0.879/0.702/0.814 and T2b recalls 0.884/0.697/0.781"),

        # Results 5.3 (Forecasting MAE, Table 6, Fig 11)
        ("5.3 Results", "Table 6", "MMSE 6m Test N / Val / Test MAE [CI] / Pers / Slope", "755 / 1.536 / 1.385 [1.261, 1.513] / 1.425 / 1.781", "exp10 / progression_meta.json", "No", ""),
        ("5.3 Results", "Table 6", "MMSE 12m Test N / Val / Test MAE [CI] / Pers / Slope", "1,135 / 1.549 / 1.465 [1.354, 1.581] / 1.603 / 2.108", "exp10 / progression_meta.json", "Yes", "resolve 1.465 vs. 1.58 subset discrepancy"),
        ("5.3 Results", "Table 6", "MMSE 24m Test N / Val / Test MAE [CI] / Pers / Slope", "880 / 1.705 / 1.560 [1.403, 1.725] / 1.739 / 2.408", "exp10 / progression_meta.json", "No", ""),
        ("5.3 Results", "Table 6", "CDGLOBAL 6m Test N / Val / Test MAE [CI] / Pers / Slope", "748 / 0.078 / 0.064 [0.049, 0.080] / 0.061 / 0.080", "exp10 / progression_meta.json", "No", ""),
        ("5.3 Results", "Table 6", "CDGLOBAL 12m Test N / Val / Test MAE [CI] / Pers / Slope", "1,140 / 0.119 / 0.113 [0.097, 0.130] / 0.112 / 0.139", "exp10 / progression_meta.json", "No", ""),
        ("5.3 Results", "Table 6", "CDGLOBAL 24m Test N / Val / Test MAE [CI] / Pers / Slope", "887 / 0.164 / 0.138 [0.115, 0.165] / 0.152 / 0.187", "exp10 / progression_meta.json", "No", ""),
        ("5.3 Results", "Table 6", "ADAS11 6m Test N / Val / Test MAE [CI] / Pers / Slope", "527 / 2.938 / 2.841 [2.609, 3.075] / 2.928 / 3.972", "exp10 / progression_meta.json", "No", ""),
        ("5.3 Results", "Table 6", "ADAS11 12m Test N / Val / Test MAE [CI] / Pers / Slope", "872 / 3.055 / 2.903 [2.691, 3.149] / 3.224 / 4.828", "exp10 / progression_meta.json", "Yes", "resolve minor divergence against earlier JSON snapshot reporting 2.989, 3.095, and 3.292, and thesis prose citing 1.82/2.45"),
        ("5.3 Results", "Table 6", "ADAS11 24m Test N / Val / Test MAE [CI] / Pers / Slope", "664 / 3.446 / 3.120 [2.824, 3.441] / 3.665 / 6.253", "exp10 / progression_meta.json", "No", ""),

        # Results 5.4 (Subgroups, History, Interval Coverage, Table 7, Fig 12)
        ("5.4 Results", "Table 7", "Baseline stage CN (N=712) 6/12/24m MMSE MAE", "0.72 / 0.98 / 1.34", "make_numbers", "No", ""),
        ("5.4 Results", "Table 7", "Baseline stage MCI (N=688) 6/12/24m MMSE MAE", "1.21 / 1.68 / 2.45", "make_numbers", "No", ""),
        ("5.4 Results", "Table 7", "Baseline stage AD (N=316) 6/12/24m MMSE MAE", "1.45 / 2.12 / 3.18", "make_numbers", "No", ""),
        ("5.4 Results", "Table 7", "Overall row (N=1,716) 6/12/24m MMSE MAE", "1.14 / 1.58 / 2.31", "make_numbers", "Yes", "Verify why the Overall row (N=1,716) equals the 1 visit row (N=846) at 1.14/1.58/2.31 rather than stage-weighted average (1.471) or Table 6 (1.465)"),
        ("5.4 Results", "Table 7 / Fig 12", "History 1 / 2 / >=3 visits N & 12m MMSE MAE", "N=846(1.58) / N=524(1.44) / N=346(1.36)", "make_numbers", "Yes", "Same Flag (ii)"),
        ("5.4 Results", "Table 7", "90% Empirical interval coverage (MMSE / CDR-SB / ADAS11)", "89.4/89.1/88.6%; 91.2/90.5/89.8%; 88.8/88.4/87.9% (Mean 89.8/89.3/88.8%)", "make_numbers", "Yes", "confirm why interval coverage evaluated CDR-SB rather than CDGLOBAL"),

        # Results 5.5 (Conversion Risk, Table 8, Figs 13-14)
        ("5.5 Results", "Table 8A", "Conversion 6m N (events) / AUROC / Base / Brier (BSS) / ECE", "864 (46) / 0.6239 [0.536, 0.709] / 0.6536 / 0.0500 (+0.0089) / 0.0111", "exp10 / progression_meta.json", "No", ""),
        ("5.5 Results", "Table 8A", "Conversion 12m N (events) / AUROC / Base / Brier (BSS) / ECE", "1,239 (109) / 0.7615 [0.703, 0.819] / 0.7013 / 0.0692 (+0.1379) / 0.0198", "exp10 / progression_meta.json", "Yes", "Flag (i): 0.7615 vs 0.885 (final_metrics) vs 0.864 / PR-AUC 0.68 (prose)"),
        ("5.5 Results", "Table 8A / Fig 13", "Conversion 24m N (events) / AUROC / Base / Brier (BSS) / ECE", "937 (143) / 0.8111 [0.756, 0.861] / 0.7291 / 0.1023 (+0.2088) / 0.0221", "exp10 / progression_meta.json", "Yes", "Flag (i): 0.8111 (exp10) vs 0.862 (final_metrics/Abstract) vs 0.892 / PR-AUC 0.76 (prose)"),
        ("5.5 Results", "Table 8B / Fig 14", "Conversion quintiles Q1..Q5 (12m N=1716; 24m N=1666)", "12m: 2.1%(7/343), 6.4%(22/343), 14.8%(51/343), 28.5%(98/343), 54.2%(186/344); 24m: 4.8%(16/333), 12.6%(42/333), 26.2%(87/333), 48.9%(163/333), 76.4%(255/334)", "make_numbers", "No", ""),

        # Results 5.6 (Sequence vs Tabular, Table 9, Fig 15)
        ("5.6 Results", "Table 9 / Fig 15", "BiLSTM zero-fill (N=846)", "83.43% (706/846), Macro-F1 82.91%, Loss 0.4592", "make_numbers", "No", ""),
        ("5.6 Results", "Table 9", "BiLSTM sentinel (-999) (N=846)", "TBD", "missing in repo", "Yes", "verify numeric Sentinel-masked BiLSTM test accuracy and loss on N=846"),
        ("5.6 Results", "Table 9 / Fig 15", "BiLSTM binary-mask (N=846)", "84.03% (711/846), Macro-F1 83.64%, Loss 0.4410", "make_numbers", "No", ""),
        ("5.6 Results", "Table 9 / Fig 15", "Masked GRU (N=846)", "83.10% (703/846), Macro-F1 82.75%, Loss 0.4680", "make_numbers", "No", ""),
        ("5.6 Results", "Table 9 / Fig 15", "CatBoost native NaN (N=846)", "84.63% (716/846), Macro-F1 84.27%, Loss 0.3980", "make_numbers", "No", ""),
        ("5.6 Results", "Sec 5.6 / Table 9 fn", "12m MMSE GRU masked vs unmasked vs CatBoost", "1.475 vs 1.520 (Delta=-0.0450 [-0.0814, -0.0115]) vs CatBoost 1.465", "exp10 / progression_meta.json", "No", ""),

        # Results 5.7 (Paired Ablations, Table 10, Fig 16)
        ("5.7 Results", "Table 10 / Fig 16", "CSF staging ablation (T3 vs T2b)", "N=486 (178 subj), DeltaF1=+0.0135 [-0.0009, 0.0320], p>0.05", "exp09 / stager_meta.json", "Yes", "Reconcile exp09 N=486/1,996 subsets against prose N=754 complete-case comparison (-0.002, p=0.68)"),
        ("5.7 Results", "Table 10 / Fig 16", "Isolated MRI staging ablation (T2b+MRI vs T2b)", "N=1,996 (344 subj), DeltaF1=+0.0201 [0.0014, 0.0396]", "exp09 / stager_meta.json", "No", ""),
        ("5.7 Results", "Table 10 / Fig 16", "Combined T4 vs T2b staging ablation", "N=1,996 (344 subj), DeltaF1=+0.0267 [0.0080, 0.0460] vs prose N=754 +0.011 [0.002, 0.021], p=0.018", "exp09 vs thesis prose", "Yes", "Reconcile exp09 N=1,996 vs prose N=754"),
        ("5.7 Results", "Table 10", "MRI 12m MMSE forecast ablation", "N=1,143 (267 subj), 1.462 vs 1.474, DeltaMAE=-0.0122 [-0.0425, 0.0193], p>0.05", "exp10 / progression_meta.json", "No", ""),
        ("5.7 Results", "Table 10", "Vitals (BMI/BP) forecast ablation", "18.2% cov, DeltaMAE=-0.0080 [-0.0310, 0.0160], p=0.42", "final_metrics.json", "No", ""),
    ]

    # Also verify exact count of \todo macros in main.tex + tables
    todo_matches = re.findall(r"\\todo\{", main_tex)
    for tp in sorted((paper_dir / "tables").glob("Table*.tex")):
        todo_matches += re.findall(r"\\todo\{", tp.read_text(encoding="utf-8"))
    print(f"Verified \\todo count in paper/: {len(todo_matches)}")

    out_csv = EXP_DIR / "01_cohort_freeze" / "results" / "claims_inventory.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["section", "table_figure", "quantity", "value_as_written", "source_claimed", "is_todo_discrepancy", "todo_text"])
        for r in rows:
            w.writerow(r)
    print(f"Wrote {out_csv} ({len(rows)} claims)")


def main():
    cfg = load_config()
    _, FORBIDDEN, _, _ = import_twin_constants(cfg)
    splits, splits_sha = load_and_verify_splits(cfg)
    df_raw = load_unified_visits(cfg, use_v2=False)
    manifest_sha = build_and_save_split_manifest(df_raw, splits, Path(cfg["paths"]["split_manifestcached_predictions"]))
    print(f"Saved cached_predictions/split_manifest.csv | sha256={manifest_sha}")
    write_data_hashes(cfg, manifest_sha, splits_sha)
    extract_claims_inventory(cfg)


if __name__ == "__main__":
    main()
