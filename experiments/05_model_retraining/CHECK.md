# Verification Checklist (`E00e_retrain`)

- **Script Executed:** [`run_all.py`](file:///D:/family/MiniProject/Allele%20Prediction/NetMAHIB_Paper/experiments/E00e_retrain/run_all.py) (`SHA-256 = 076b75e772c6a219d0a24645c02083e746e5cf17f50aa45800192fdffd6aea99`, exited `0`, elapsed `312.74s`)
- **Pre-Specified Rules Followed:** [`RULES.md`](file:///D:/family/MiniProject/Allele%20Prediction/NetMAHIB_Paper/experiments/E00e_retrain/RULES.md) (written and locked before code execution)
- **Single Source of Truth:** [`numbers_final.md`](file:///D:/family/MiniProject/Allele%20Prediction/NetMAHIB_Paper/experiments/E00e_retrain/results/numbers_final.md) and [`numbers_final.json`](file:///D:/family/MiniProject/Allele%20Prediction/NetMAHIB_Paper/experiments/E00e_retrain/results/numbers_final.json)
- **`paper/` Status:** Untouched (no manuscript, table, or figure files inside `paper/` were edited).

---

## 1. What Changed (`apoe4_count` Fix, Audit & Full Retrain)

1. **Corrected Dataset Built in Isolation:**
   - Created [`unified_visits_corrected.parquet`](file:///D:/family/MiniProject/Allele%20Prediction/NetMAHIB_Paper/experiments/E00e_retrain/data/unified_visits_corrected.parquet) (`SHA-256 = 9dfffd932ea92f10f3275b1d8d2cd0886f9c91b05ad885694d5a2c3b2ab43cf2`), leaving original [`unified_visits.parquet`](file:///D:/family/MiniProject/Allele%20Prediction/server/data/unified_visits.parquet) unmodified (`SHA-256 = e8812ddacbe2b01f5e78444dc76d25e2c6fda64324e3cc93196b4ed70c64bff7`).
   - Verified every distinct raw genotype string against expected `{0, 1, 2, NaN}` count in [`apoe_parser_verification.csv`](file:///D:/family/MiniProject/Allele%20Prediction/NetMAHIB_Paper/experiments/E00e_retrain/results/apoe_parser_verification.csv): fixed underscore genotypes `'2_4'` (`0 -> 1` in `453` raw rows), `'3_4'` (`0 -> 1` in `6,950` raw rows), and `'4_4'` (`0 -> 2` in `1,767` raw rows). Total changed rows: **`9,170 / 22,168` raw rows** and **`8,700 / 21,055` filtered consultations**.
   - Checked `ADNIMERGE_13Aug2025.csv` fallback: **`0` additional rows** were recoverable by `PTID` (`337 / 21,055` filtered consultations, `1.60%`, remain `NaN`). Observed APOE $\varepsilon 4$ carrier prevalence among the `20,718` genotyped consultations ([`apoe_availability_summary.csv`](file:///D:/family/MiniProject/Allele%20Prediction/NetMAHIB_Paper/experiments/E00e_retrain/results/apoe_availability_summary.csv)): `43.05%` overall (`30.42%` in `CN`, `43.64%` in `MCI`, `66.54%` in `AD`).
2. **Audit of the `337` Remaining `NaN` Consultations ([`apoe_remaining_nan_audit.csv`](file:///D:/family/MiniProject/Allele%20Prediction/NetMAHIB_Paper/experiments/E00e_retrain/results/apoe_remaining_nan_audit.csv)):**
   - Diagnosis mix: `183 CN (54.30%)`, `116 MCI (34.42%)`, `38 AD (11.28%)`. Split mix: `213 train (63.20%)`, `60 val (17.80%)`, `64 test (18.99%)`.
   - Protocol/merge artifact confirmed: **`281 / 337 (83.38%)`** have `ORIGPROT = COLPROT = NOT_IN_ADNIMERGE` (missing `19.43%` within `NOT_IN_ADNIMERGE` rows), `44` are `ADNI3` (`13.06%`), `10` are `ADNI2` (`2.97%`), `2` are `ADNIGO` (`0.59%`), and `0` are `ADNI1`.
   - Heavy co-missingness: among the `337` `NaN` rows, `100.0%` also lack `ABETA`, `84.87%` lack `MMSE`, `84.27%` lack `sex` & `education_years`, and `80.71%` lack `hippo_combined_norm`.
   - **Implication for old vs new models:** In the old buggy pipeline, the `8,700` underscore carrier rows were corrupted to `0.0` (conflating carriers with non-carriers) rather than left as `NaN`, while the `337` `NaN` rows are mostly unmerged `NOT_IN_ADNIMERGE` / `CN`-skewed sparse rows (`54.3%` CN vs `39.78%` CN in genotyped rows), meaning any CatBoost `NaN`-indicator branch primarily isolates unmerged sparse CN records rather than informative biological missingness.
3. **Retrained Weights & Recomputed Results:**
   - Retrained `27` models strictly on `train` (early stopping and Model A softmax temperature fitting strictly on `val`) saved in `experiments/_private/e00e_weights/`: unified `stager_model_e00e.cbm` (`T=0.9575`), tier-specific `T1` (`T=0.7324`), `T1b` (`T=0.8366`), `T2a` (`T=0.9169`), `T2b` (`T=0.9124`), `T3` (`T=0.9730`), `T4` (`T=0.9575`), Part 4 comparators `T1_noAPOE` (`T=1.2477`) & `T2b_noAPOE` (`T=0.9832`), `9` `Model B` regressors (`MMSE`/`CDGLOBAL`/`TOTSCORE` at `6/12/24m`), `9` `Conversion` classifiers (`(iii)` AD-only MCI, `(ii)` AD-only CN+MCI, `(i)` any-worsening CN+MCI at `6/12/24m`, using exact `E00b`/`exp10` Logloss settings without class weighting), plus paired `+MRI` / `+Vitals` ablation models.
   - **Major Changes Observed After Fixing APOE:**
     - **Tier-specific `T1` Macro-F1:** `0.3765 [0.3325, 0.4203]` -> **`0.4625 [0.4172, 0.5054]`** (`+0.0860`, ECE `0.0223`).
     - **Part 4 Pre-Specified APOE Contrasts ([`part4_apoe_contribution.csv`](file:///D:/family/MiniProject/Allele%20Prediction/NetMAHIB_Paper/experiments/E00e_retrain/results/part4_apoe_contribution.csv)):** Adding APOE improves `T1` staging significantly (**`+0.0788 [+0.0294, +0.1231]`, `p_perm = 0.0015`, `p_Holm = 0.0090`** in `staging` `m=6`), whereas once full cognitive/functional tests are observed in `T2b`, APOE adds no significant gain (`+0.0067 [-0.0125, +0.0255]`, `p_perm = 0.4850`, `p_Holm = 0.4850`).
     - **TreeSHAP `APOE4` Importance Share ([`treeshap_modality_comparison.csv`](file:///D:/family/MiniProject/Allele%20Prediction/NetMAHIB_Paper/experiments/E00e_retrain/results/treeshap_modality_comparison.csv)):** `TierSpecific_T1` jumped `2.49% -> 43.67%` (`+41.17 pp`), `Conv_AD_only_MCI_12m` jumped `0.02% -> 17.78%` (`+17.76 pp`), `TierSpecific_T2b` jumped `0.30% -> 6.83%` (`+6.53 pp`), and `Unified_ModelA_T4` jumped `0.06% -> 5.28%` (`+5.21 pp`).
     - **Staging Holm Family (`m=6`, [`paired_contrasts_holm_corrected.csv`](file:///D:/family/MiniProject/Allele%20Prediction/NetMAHIB_Paper/experiments/E00e_retrain/results/paired_contrasts_holm_corrected.csv)):** `Staging: CSF (T3 vs T2b) [ABETA non-null]` (`N=486, 178 subj`) changed from non-significant to **`delta = +0.0176 [+0.0053, +0.0314]`, `p_perm = 0.0078`, `p_Holm = 0.0390`**. Meanwhile, `Isolated MRI (T2b+MRI vs T2b)` (`+0.0182 [+0.0020, +0.0357]`, `p_perm = 0.0381`), `Multimodal (T4 vs T2b)` (`+0.0230 [+0.0057, +0.0416]`, `p_perm = 0.0167`), and `Complete CSF+MRI (T4 vs T2b)` (`+0.0299 [+0.0064, +0.0531]`, `p_perm = 0.0181`) have cluster CIs and raw `p_perm < 0.05` but `p_Holm = 0.0668–0.0762` under `m=6` (`disagree_ci_vs_holm = True`).

---

## 2. What Did NOT Change

- **Locked Study Setup:** Subject-grouped split manifest (`SHA-256 = e83576e288b0785e658462ac85f4378ef35891799e8ab213e3b61edd4fc0ff2c`), seed (`42`), bootstrap (`B = 1,000`), permutation (`P = 10,000`), feature tier sets, hyperparameters, endpoints, and evaluation horizons (`6/12/24m`) are unchanged.
- **Sequence Benchmark (`N = 2,130`, `350` subjects):** Explicitly asserted `SEQ_COLS = ['entry_age', 'CDGLOBAL', 'MMSE', 'TOTSCORE', 'visit_month']` contains zero APOE features (`sequence_uses_apoe = False`); sequence metrics and the `sequence` Holm family (`m=10`) remain identical to `E00b`/`E00c`.
- **Headline Performance Outside `T1`:**
  - Tier-specific staging `T1b..T4` Macro-F1 shifted minimally (`+0.0050` to `+0.0147`: `T2b` `0.7660 -> 0.7717`, `T4` `0.7725 -> 0.7872`). Unified masked Model A remains weak on sparse tiers (`T1`: `0.3305`, `T1b`: `0.3119`) compared with tier-specific models (`0.4625`, `0.5759`).
  - `Model B` MAEs and calibration stayed nearly identical (`MMSE@12m`: `1.4652 -> 1.4667` vs Persistence `1.6026`, `p_Holm = 0.0264`; `90%` Mondrian conformal coverage `89.33%–93.11%` across all 9 target-horizon cells in [`model_b_coverage_corrected.csv`](file:///D:/family/MiniProject/Allele%20Prediction/NetMAHIB_Paper/experiments/E00e_retrain/results/model_b_coverage_corrected.csv)).
  - `Conversion` AUROCs stayed stable (`iii_AD_only_MCI_only`: `6m = 0.7810`, `12m = 0.8549`, `24m = 0.8448`, `BSS = +0.0320 / +0.1923 / +0.2573`, `ECE <= 0.0382`), outperforming `Stage+MMSE_LogReg` after Holm at `12m` (`+0.1012`, `p_Holm = 0.0022`) and `24m` (`+0.0949`, `p_Holm = 0.0056`), while `6m` remains non-significant (`+0.0867`, `p_Holm = 0.1392`). The `12m` supplementary non-monotonicity (`Q2 5.24% > Q3 3.64%`) persists.
  - Null/negative results held: `CDGLOBAL` never beats Persistence after Holm (`p_Holm >= 0.2754`), and neither `+MRI` (`N=978` observed, `p_Holm = 1.0`) nor `+Vitals` (`N=1,127` observed, `p_Holm = 1.0`) improves 12-month MMSE forecasting.

---

## 3. Movements Greater Than Old 95% CI Width (`OLD vs NEW`)

Per [`old_vs_new_comparison.md`](file:///D:/family/MiniProject/Allele%20Prediction/NetMAHIB_Paper/experiments/E00e_retrain/results/old_vs_new_comparison.md) and [`old_vs_new_comparison.csv`](file:///D:/family/MiniProject/Allele%20Prediction/NetMAHIB_Paper/experiments/E00e_retrain/results/old_vs_new_comparison.csv) across all `24` headline metrics (`6` staging tiers + `9` Model B + `9` conversion cells):

- **Moved strictly `> old_ci_width`:** **`0 / 24` rows**.
- **Near-threshold AND Moved Outside Old 95% CI:** **`Staging_TierSpecific T1 Macro-F1`** moved by **`+0.0860`** (`0.3765 [0.3325, 0.4203]` -> `0.4625 [0.4172, 0.5054]`), which is **`97.95%` of the old CI width (`0.0878`)** and lies **entirely outside the old 95% CI** (`moved_outside_old_ci = YES`).
- All remaining **`23 / 24`** headline quantities changed within both the old CI width and the old 95% confidence interval bounds (`moved_outside_old_ci = No`).

---

## 4. Part 1(d) Broader Feature Integrity Audit (200 Random Subjects, `1,470` Consultations)

Reported in [`derived_feature_integrity_200subj.csv`](file:///D:/family/MiniProject/Allele%20Prediction/NetMAHIB_Paper/experiments/E00e_retrain/results/derived_feature_integrity_200subj.csv):

- **Passed (`0` disagreements):** Corrected `apoe4_count` (`1,470`), `entry_age` (`1,470`), `DIAGNOSIS` (`1,470`), `MMSCORE` (`812`), `CDGLOBAL` (`835`), `TOTSCORE` (`802`), `CDRSB` (`835`), `FAQTOTAL` (`827`), `MOCA` (`191`), CSF `<`/`>` boundary strip (`ABETA` `163`, `TAU` `164`, `PTAU` `163`), `ADSP_PHC_T1_FS` MRI backward join (`834` checks: `0` negative gaps, `0` `>180d` gaps), and `VITALS` backward join (`1,460` checks: `0` future leaks, `0` out-of-range BMI/BP; note: Vitals backward join has no max-lag cap beyond `exam_date`).
- **Pre-existing non-APOE Bugs Identified (NOT altered in `E00e` per Rule 1):**
  1. **`sex` and `education_years` suffix shadowing (`243 / 1,470 = 16.53%` sample consultations `NaN`):** `value_mismatch_both_nonnull = 0`, but `data_build.py` merges `PTDEMOG` with `suffixes=("", "_demog")` and retains `ADNIMERGE` values instead of coalescing `_demog`, leaving `PTDEMOG`-documented visits `NaN` (notably `84.27%` of `NOT_IN_ADNIMERGE` sparse visits).
  2. **`whole_brain_norm` mixed-unit corruption (`169 / 1,003 = 16.85%` sample rows; `2,524` rows in full parquet) + `NaN hippo_combined_norm` on `mri_obs == 1` (`177 / 1,011 = 17.51%`):** When `mri_source == "adnimerge"`, raw `WholeBrain` (`~1e6 mm^3`) was written directly into `whole_brain_norm` alongside ICV-normalized `ADSP` fractions (`~0.57–0.85`), and `ADNIMERGE` hippocampal volume was written only to `hippo_combined` leaving `hippo_combined_norm` as `NaN`.
  3. **`FEATURE_TIERS['T4']` absent column names (`10 / 31 = 32.26%` T4 features):** `10` regional FreeSurfer column names listed in `FEATURE_TIERS["T4"]` (e.g., `lh_entorhinal_thickness`, `rh_entorhinal_thickness`, `lh_amygdala_norm`, `rh_amygdala_norm`, `lh_midtemporal_thickness`) do not match column names in `unified_visits.parquet` and are therefore permanently `NaN` across all rows.

---

## 5. Decisions You Must Make Before Editing `paper/`

1. **Lock `E00e_retrain` as the Active Numbers Source:** Confirm replacing all superseded `E00b`/`E00c` ADNI metrics in `paper/` with `experiments/E00e_retrain/results/numbers_final.json`.
2. **Scope Decision on the 3 Non-APOE Bugs Found in Part 1(d):** Decide either:
   - *(Option A — Recommended before final submission if T4/MRI claims matter):* Run an isolated `E00f_data_fixes` pass fixing `_demog` coalescing, `whole_brain_norm`/`hippo_combined_norm` ICV normalization on `adnimerge` rows, and verifying the `10` `T4` MRI column names, OR
   - *(Option B):* Keep `E00e` frozen as-is, remove or avoid reliance on broken `T4` features (`10/31` absent + mixed `whole_brain_norm`), and document those dataset properties as data limitations.
3. **Approve Interpretation of the `staging` Holm Family (`m = 6`):**
   - `T1 vs T1_noAPOE` (`+0.0788`, `p_Holm = 0.0090`) and `T3 vs T2b` CSF (`+0.0176`, `p_Holm = 0.0390`) pass Holm at `0.05`.
   - `T2b+MRI vs T2b`, `T4 vs T2b` (MRI), and `T4 vs T2b` (CSF+MRI) pass unadjusted `p_perm` (`0.0167–0.0381`) and 95% cluster CIs, but are `p_Holm = 0.0668–0.0762` under `m = 6`. Confirm that the manuscript will explicitly report both raw `p_perm`/95% CI and Holm `p` (`> 0.05`), avoiding claims of Holm-adjusted significance for MRI on staging.
4. **Keep Tier-Specific Staging Primary & Note Training Anomaly:** Unified `stager_model_e00e.cbm` still degrades sharply under feature masking on `T1` (`0.3305`) and `T1b` (`0.3119`), so keeping tier-specific models (`T1 = 0.4625`, `T1b = 0.5759`, `T2b = 0.7717`, `T4 = 0.7872`) as the main staging table (`E00c` decision) remains strongly justified.
5. **Confirm whether `paper/` or any external-validation / cohort-table updates are next** once Decisions 1–3 are settled (note: `E00e` re-ran all ADNI `E00`/`E00b`/`E00c` evaluations; Phase-1 / OASIS or `Fig03` updates were not modified by `E00e`).
