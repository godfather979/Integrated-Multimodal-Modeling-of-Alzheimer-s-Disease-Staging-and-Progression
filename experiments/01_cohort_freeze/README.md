# E00_freeze — Frozen Single-Run Re-Evaluation and Reconciliation

Runs one end-to-end frozen evaluation on the ADNI held-out test split (`splits.json`, `seed=42`, `B=1000` patient-cluster bootstraps, `10000` paired cluster permutations) and reconciles all conflicting numbers reported in `paper/main.tex` and `paper/tables/`.

## Outputs
- `COHORT_DEFINITIONS.md`: Verbatim code-quoted cohort & baseline definitions
- `RECONCILIATION.md`: Side-by-side audit of every paper discrepancy with root causes and recommended single frozen value
- `CHECK.md`: Execution log, key verified numbers, surprises/failures, and items for author sign-off
- `results/claims_inventory.csv`: Inventory of numeric claims and `\todo` flags in `paper/`
- `results/e00_frozen_results.json` + CSVs (`model_a_tiers.csv`, `model_a_variants.csv`, `model_b_regression.csv`, `model_b_subgroups_history.csv`, `model_b_coverage.csv`, `conversion_metrics.csv`, `conversion_quintiles.csv`, `paired_ablations.csv`, `sequence_comparison.csv`, `numbers_to_update.csv`)

## Execution
```powershell
& "D:\family\MiniProject\Allele Prediction\venv\Scripts\python.exe" "D:\family\MiniProject\Allele Prediction\NetMAHIB_Paper\experiments\E00_freeze\run.py"
```
