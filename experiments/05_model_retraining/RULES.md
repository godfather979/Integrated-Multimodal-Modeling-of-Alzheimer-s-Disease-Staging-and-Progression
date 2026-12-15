# Pre-Specified Rules — `E00e_retrain` (Locked Before Execution)

These rules were written and locked **before running any code in `experiments\E00e_retrain\`**. No deviations are permitted after execution begins.

1. **Single Data Modification:**
   - The **only** modification to the feature pipeline is fixing `apoe4_count` using a corrected genotype string parser (splitting on `_`, `/`, `,`, whitespace; counting alleles equal to `"4"` in `{0, 1, 2}`, `NaN` for missing/non-standard) followed by fallback to `ADNIMERGE.APOE4` strictly where a participant has a documented `APOE4` value in ADNIMERGE.
   - All other components remain bit-identical to `E00_freeze` / `E00b_closeout` / `E00c_lock`: identical `splits.json` / `experiments\_private\split_manifest.csv` (`seed = 42`), random seeds (`42`), CatBoost hyperparameters, feature lists, tiers (`T1`, `T1b`, `T2a`, `T2b`, `T3`, `T4`), endpoints, temperature-scaling NLL optimization on `val`, patient-cluster bootstrap (`B = 1,000`), and cluster permutation (`P = 10,000`) settings.

2. **No Test-Based Model Selection:**
   - Model selection decisions already locked in `E00b_closeout` and `E00c_lock` (`DECISIONS.md`: primary conversion endpoint = `iii_AD_only_MCI_only`, secondary = `ii_AD_only_CN_MCI`, supplementary = `i_any_worsening_CN_MCI`; tier-specific CatBoost models `T1..T4` as the main staging table alongside unified `stager_model.cbm`; `exp10` level CatBoost regressors) stand unchanged and will not be revisited using test outcomes.
   - Early stopping and temperature scaling occur **strictly on the validation split (`val`)**, with zero access to held-out `test` data during training, calibration, or model saving.

3. **Result Replacement & Internal Audit:**
   - Re-computed E00e results become the new single source of truth in `experiments\E00e_retrain\results\numbers_final.{json,md}`.
   - Prior E00/E00b/E00c results remain archived inside `experiments\` strictly for internal audit (`OLD vs NEW` comparison) and must not enter `paper\`.

4. **Workspace & Data Isolation:**
   - Never modify `server\`, `research_paper\`, `master_latex\`, `combined_papers_staging\`, `paper\`, or the original `server\data\unified_visits.parquet`.
   - Build the corrected dataset strictly at `experiments\E00e_retrain\data\unified_visits_corrected.parquet` and store all newly trained `.cbm` model weights strictly inside `experiments\_private\e00e_weights\`.

5. **Pre-Specified Part 4 APOE Contribution Test:**
   - Train clean ablation comparators `T1_noAPOE` (`3` features) and `T2b_noAPOE` (`9` features) on identical `train`/`val` splits and temperature-scale on `val`.
   - Evaluate paired test `Delta Macro-F1` (`with APOE - without APOE`) via cluster bootstrap + permutation on all `N = 3,022` test visits (`456` subjects), and append both contrasts to the `staging` Holm–Bonferroni family (`m = 4 + 2 = 6` contrasts).
