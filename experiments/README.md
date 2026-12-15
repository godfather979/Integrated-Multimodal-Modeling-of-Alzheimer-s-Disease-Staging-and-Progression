# Experiments

Reproducible evaluation, retraining, figure generation, and paper-table scripts for the Alzheimer's Digital Twin study.

## Directory Structure

| Folder | Purpose |
|---|---|
| `common/` | Shared configuration (`config.yaml`), data loaders (`loaders.py`), and evaluation metrics (`metrics.py`). |
| `cached_predictions/` | Saved test-set prediction CSVs and split manifests used by downstream evaluation and figure scripts. |
| `01_cohort_freeze/` | Cohort definitions, data freeze, and baseline reconciliation. |
| `02_sequential_evaluation/` | Sequential current-visit and next-visit model evaluation. |
| `03_locked_metrics/` | Locked model decisions and final metric tables. |
| `04_apoe_validation/` | APOE genotype tracing and validation. |
| `05_model_retraining/` | Full model retraining pipeline (`run_all.py`). |
| `06_paper_tables_and_audit/` | Final paper table generation (`build_paper_tables.py`), ESM1, and paper audit (`audit_paper.py`). |
| `07_phase_evaluation/` | Pre-specified phase evaluation (`run_e09.py`). |
| `08_network_analysis/` | Network/graph analysis (`run_network.py`). |
| `figures/` | Publication figure generation (`run_all_figures.py`, `FIGURE_INDEX.md`). |
