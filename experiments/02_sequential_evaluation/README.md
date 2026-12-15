# E00b_closeout — Close-Out of E00 (Label Audit, Validation Selection, Tier-Specific Models, Multiplicity)

Executes Parts A–F using the exact frozen split (`splits.json` / `_private/split_manifest.csv`, `seed=42`, `B=1000`, `P=10000`):
- **Part A:** Conversion label audit (`any worsening` vs `AD-only CN+MCI` vs `AD-only MCI`), quintile trend tests (Spearman + Jonckheere-Terpstra), tie analysis, 12m non-monotonicity diagnosis, and paired $\Delta\text{AUROC}$ vs `Stage+MMSE` and `Stage-only` baselines.
- **Part B:** Strictly validation-only comparison (`stager_model` vs `stager_model_v2`; `exp10` vs `progression_gbm_delta`).
- **Part C:** Tier-specific staging models (`T1..T4`) with validation-fitted temperature scaling compared side-by-side against E00 unified-model masking.
- **Part D:** Family-wise Holm-Bonferroni multiplicity adjustment and CI-vs-permutation-p consistency audit across all E00 paired contrasts.
- **Part E:** Extra paired accuracy tests with Holm adjustment on identical `splits.json` test sequence windows (`N=2,130`).
- **Part F:** Single source of truth (`results/numbers_final.json`, `results/numbers_final.md`) with cryptographic SHA-256 registry, plus `CHECK.md`.
