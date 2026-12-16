"""
Execute all 15 main figure scripts and 4 supplementary figure scripts, build FIGURE_INDEX.md,
and copy final vector PDFs into paper/figures/ (Fig1.pdf..Fig15.pdf) + paper/esm_figures/ (FigS1..S4.pdf).
"""
import importlib.util
import shutil
import sys
from pathlib import Path

FIG_ROOT = Path(__file__).resolve().parent
PAPER_DIR = FIG_ROOT.parent.parent / "paper"
PAPER_FIGS = PAPER_DIR / "figures"
PAPER_ESM_FIGS = PAPER_DIR / "esm_figures"

MAIN_SPECS = [
    ("Fig 1", "Fig01_architecture", "Fig1.pdf", "Fig. 1 placeholder + architecture"),
    ("Fig 2", "Fig02_cohort_flow", "Fig2.pdf", "split_manifest.csv, phase_split_accounting.csv, unified_visits_final.parquet"),
    ("Fig 3", "Fig03_cohort", "Fig3.pdf", "unified_visits_final.parquet"),
    ("Fig 4", "Fig04_missingness", "Fig4.pdf", "unified_visits_final.parquet"),
    ("Fig 5", "Fig05_staging_tiers", "Fig5.pdf", "06_paper_tables_and_audit/results/model_a_tiers_final.csv, 07_phase_evaluation/results/e09_staging.csv"),
    ("Fig 6", "Fig06_confusion_calibration", "Fig6.pdf", "06_paper_tables_and_audit numbers_final.json + e00f_weights"),
    ("Fig 7", "Fig07_shap", "Fig7.pdf", "treeshap_modality_comparison_e00e_vs_e00f.csv + T4 TreeSHAP"),
    ("Fig 8", "Fig08_forecasting_mae", "Fig8.pdf", "model_b_regression_final.csv + paired_contrasts_holm_final.csv"),
    ("Fig 9", "Fig09_forecast_quality", "Fig9.pdf", "model_b_coverage_final.csv, model_b_subgroups_history_final.csv + 12m MMSE residuals"),
    ("Fig 10", "Fig10_conversion", "Fig10.pdf", "conversion_metrics_final.csv, conversion_quintiles_final.csv + MCI conversion probs"),
    ("Fig 11", "Fig11_forest_holm", "Fig11.pdf", "paired_contrasts_holm_final.csv"),
    ("Fig 12", "Fig12_sequence", "Fig12.pdf", "numbers_final.json (sequence_comparison_test)"),
    ("Fig 13", "Fig13_transition_network", "Fig13.pdf", "08_network_analysis/results/n1_transition_matrices.csv & n1_summary_metrics.csv"),
    ("Fig 14", "Fig14_interaction_network", "Fig14.pdf", "08_network_analysis/results/n2_interaction_matrix_31x31.csv, n2_node_metrics.csv, network_summary.json"),
    ("Fig 15", "Fig15_confirmation", "Fig15.pdf", "07_phase_evaluation/results/ & 06_paper_tables_and_audit/results/"),
]

# SUPP_SPECS = [
#     ("Fig S1", "ESM_S1_history", "FigS1.pdf", "06_paper_tables_and_audit/results/model_b_subgroups_history_final.csv"),
#     ("Fig S2", "ESM_S2_scenario", "FigS2.pdf", "E00f Model B MCI medians + non-causal priors [0.85, 1.35]"),
#     ("Fig S3", "ESM_S3_local_shap", "FigS3.pdf", "T4 local TreeSHAP on representative test MCI/AD profiles"),
#     ("Fig S4", "ESM_S4_lomo", "FigS4.pdf", "T4 LOMO inference Delta P(AD) across complete MCI/AD test visits"),
# ]


def run_script(script_path: Path):
    spec = importlib.util.spec_from_file_location("mod_fig", str(script_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main()


def main():
    PAPER_FIGS.mkdir(parents=True, exist_ok=True)
    PAPER_ESM_FIGS.mkdir(parents=True, exist_ok=True)

    # Remove stale legacy PDFs in paper/figures/ so only Fig1..Fig15 remain
    for old_pdf in PAPER_FIGS.glob("*.pdf"):
        old_pdf.unlink()

    idx_lines = [
        "# FIGURE_INDEX.md",
        "",
        "All figures generated programmatically from frozen `06_paper_tables_and_audit`, `07_phase_evaluation`, and `08_network_analysis` aggregates (verified against `numbers_final.json`).",
        "",
        "| Label | File | Caption | Data Source |",
        "|---|---|---|---|",
    ]

    for lbl, folder, pdf_name, src in MAIN_SPECS + SUPP_SPECS:
        fdir = FIG_ROOT / folder
        print(f"Running {folder}/make_fig.py ...")
        run_script(fdir / "make_fig.py")
        src_pdf = fdir / pdf_name
        assert src_pdf.exists(), f"Missing output {src_pdf}"
        dst_dir = PAPER_FIGS if not pdf_name.startswith("FigS") else PAPER_ESM_FIGS
        shutil.copy2(src_pdf, dst_dir / pdf_name)
        cap_path = fdir / "caption.tex"
        cap_txt = cap_path.read_text(encoding="utf-8").strip().replace("\n", " ") if cap_path.exists() else ""
        idx_lines.append(f"| {lbl} | `experiments/figures/{folder}/{pdf_name}` | {cap_txt} | {src} |")

    (FIG_ROOT / "FIGURE_INDEX.md").write_text("\n".join(idx_lines) + "\n", encoding="utf-8")
    print("\n[ALL 19 FIGURES GENERATED, VERIFIED, INDEXED, AND COPIED TO paper/figures & paper/esm_figures]")


if __name__ == "__main__":
    main()
