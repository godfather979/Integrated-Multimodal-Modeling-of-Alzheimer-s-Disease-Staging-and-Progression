# DECISIONS.md — Locked Analytical & Endpoint Decisions (`E00c_lock`)

This document locks all model, endpoint, multiplicity, and provenance decisions following `E00_freeze` and `E00b_closeout`. All numeric reporting in the manuscript must follow `experiments\E00b_closeout\results\numbers_final.json` (updated in `E00c`) and the frozen tables in `experiments\E00c_lock\`.

---

## (a) Locked Conversion Endpoint Hierarchy
1. **Primary Endpoint — AD-only conversion on MCI anchors (`iii_AD_only_MCI_only`):**
   - Anchor filter: `anchor_dx == 2` (`MCI`), non-missing `anchor_MMSE`.
   - Event definition: `future_dx == 3` (`AD`) within horizon $h \pm 3$ months.
   - Held-out ADNI test sample sizes: `6m N=527 (25 events, 134 subj)`, `12m N=707 (74 events, 165 subj)`, `24m N=523 (109 events, 130 subj)`.
2. **Secondary Endpoint — AD-only conversion on CN+MCI anchors (`ii_AD_only_CN_MCI`):**
   - Anchor filter: `anchor_dx in {1, 2}` (`CN` or `MCI`), non-missing `anchor_MMSE`.
   - Event definition: `future_dx == 3` (`AD`).
   - Test sample sizes: `6m N=864 (28 events, 195 subj)`, `12m N=1,239 (77 events, 277 subj)`, `24m N=937 (109 events, 217 subj)`.
3. **Supplementary Endpoint — Diagnostic worsening on CN+MCI anchors (`i_any_worsening_CN_MCI`):**
   - Original `exp10_progression.py` (lines 193–196) label: `converted = int(future_dx > anchor_dx)` on `anchor_dx < 3`.
   - Explicitly counts `CN -> MCI` (`2 > 1`) alongside `CN -> AD` and `MCI -> AD`, and must be labeled **diagnostic worsening** rather than incident AD conversion.
   - Test sample sizes: `6m N=864 (46 events)`, `12m N=1,239 (109 events)`, `24m N=937 (143 events)`.

---

## (b) Locked Frozen Models (Validated Strictly on `df_val` / `anc_va`)
1. **Unified Reference Stager:** `server\ml\twin\weights\stager_model.cbm` (31-feature CatBoost, `SHA-256 = fb52044abec652482fa7c59c6c1357be351798a1b0ae8d19c5f41d2381fa81aa`; selected over `stager_model_v2.cbm` on `VAL_ONLY` `T2b` [`0.7586` vs `0.7429` Macro-F1; `ECE=0.0204` vs `0.0351`] and statistically tied at `T4` [`0.7638` vs `0.7652`]). Used for the unified-masking reference column and paired modality ablations (`T2b`, `T3`, `T2b_MRI`, `T4`).
2. **Forecasting Regressors:** Frozen `exp10` level CatBoost regressors (`progression_gbm_{MMSE,CDGLOBAL,TOTSCORE}_{6,12,24}m.cbm`; selected over `v2` delta regressors on `VAL_ONLY` MMSE MAE at 12m [`1.5492` vs `1.5707`] and 24m [`1.7051` vs `1.7448`]; 6m [`1.5360` vs `1.5169`]).

---

## (c) Main Cross-Sectional Staging Table: Tier-Specific CatBoost Models (`T1`–`T4`)
- Because masking `MMSE` inside unified `stager_model.cbm` collapses both `T1` and `T1b` to majority-class `CN` predictions (`Macro-F1 = 0.1889`, `ECE = 0.0999 / 0.2851`), the **main staging table reports dedicated tier-specific CatBoost models (`T1`, `T1b`, `T2a`, `T2b`, `T3`, `T4`)** calibrated with validation-fitted temperature scaling ($T_{\text{val}} \in \{0.6990, 0.9620, 0.5626, 1.0268, 0.9908, 0.8554\}$), alongside the unified-model masked `Macro-F1 (ECE)` reference column:
  - `T1` (`4` feat): `research_paper\validation\stager_T1.cbm` (clean-room verified `0.00e+00` prob diff)
  - `T1b` (`5` feat): `research_paper\validation\stager_T1b.cbm` (clean-room verified `0.00e+00` prob diff)
  - `T2a` (`7` feat): `experiments\_private\e00b_weights\stager_tier_specific_T2a.cbm`
  - `T2b` (`10` feat): `experiments\_private\e00b_weights\stager_tier_specific_T2b.cbm`
  - `T3` (`15` feat): `experiments\_private\e00b_weights\stager_tier_specific_T3.cbm`
  - `T4` (`31` feat): `experiments\_private\e00b_weights\stager_tier_specific_T4.cbm`

---

## (d) Locked Holm-Bonferroni Multiplicity Families (`45` Paired Contrasts Total)
All paired contrasts are tested via subject-cluster permutation (`P=10,000`) with patient-cluster bootstrap 95% CIs (`B=1,000`, `seed=42`) and adjusted by Holm–Bonferroni **strictly within these four pre-specified families**:

1. **`staging` ($m = 4$ contrasts; test Macro-F1 modality ablations):**
   - `Staging: CSF (T3 vs T2b) [ABETA non-null]` (`N=486`, `178` subj)
   - `Staging: Isolated MRI (T2b+MRI vs T2b) [mri_obs==1]` (`N=1,996`, `344` subj)
   - `Staging: Multimodal (T4 vs T2b) [mri_obs==1]` (`N=1,996`, `344` subj)
   - `Staging: Complete CSF+MRI (T4 vs T2b) [ABETA & mri_obs==1]` (`N=472`, `177` subj)

2. **`forecasting` ($m = 13$ contrasts; Model B vs Persistence MAE + 12m MMSE modality ablations):**
   - `Forecast 12m MMSE: +MRI vs Base (all valid test anchors)` (`N=1,135`, `266` subj)
   - `Forecast 12m MMSE: +MRI vs Base (mri_obs==1 anchors only)` (`N=978`, `246` subj)
   - `Forecast 12m MMSE: +Vitals vs Base (all valid test anchors)` (`N=1,135`, `266` subj)
   - `Forecast 12m MMSE: +Vitals vs Base (vitals_obs==1 anchors only)` (`N=1,127`, `263` subj)
   - `MMSE@6m vs Persistence` (`N=755`, `225` subj)
   - `CDGLOBAL@6m vs Persistence` (`N=748`, `225` subj)
   - `TOTSCORE@6m vs Persistence` (`N=527`, `225` subj)
   - `MMSE@12m vs Persistence` (`N=1,135`, `266` subj)
   - `CDGLOBAL@12m vs Persistence` (`N=1,140`, `271` subj)
   - `TOTSCORE@12m vs Persistence` (`N=872`, `265` subj)
   - `MMSE@24m vs Persistence` (`N=880`, `223` subj)
   - `CDGLOBAL@24m vs Persistence` (`N=887`, `233` subj)
   - `TOTSCORE@24m vs Persistence` (`N=664`, `220` subj)

3. **`conversion` ($m = 18$ contrasts; $\Delta\text{AUROC}$ vs `Stage+MMSE_LogReg` and `Stage_only_LogReg` across all 3 endpoints $\times$ 3 horizons):**
   - `Primary: AD-only (MCI) @{6,12,24}m` vs `Stage+MMSE_LogReg` and `Stage_only_LogReg` (6 contrasts)
   - `Secondary: AD-only (CN+MCI) @{6,12,24}m` vs `Stage+MMSE_LogReg` and `Stage_only_LogReg` (6 contrasts)
   - `Supplementary: Any worsening (CN+MCI) @{6,12,24}m` vs `Stage+MMSE_LogReg` and `Stage_only_LogReg` (6 contrasts)

4. **`sequence` ($m = 10$ contrasts; $\Delta$ accuracy % across identical `next_visit` and `current_visit` 3-visit test windows, `N=2,130`, `350` subj):**
   - `[next_visit]` `BinaryMask BiLSTM vs ZeroFill BiLSTM`, `BinaryMask BiLSTM vs Sentinel BiLSTM`, `CatBoost vs ZeroFill BiLSTM`, `CatBoost vs Sentinel BiLSTM`, `Persistence vs CatBoost` (5 contrasts)
   - `[current_visit]` `BinaryMask BiLSTM vs ZeroFill BiLSTM`, `BinaryMask BiLSTM vs Sentinel BiLSTM`, `CatBoost vs ZeroFill BiLSTM`, `CatBoost vs Sentinel BiLSTM`, `Persistence vs CatBoost` (5 contrasts)

---

## (e) Exact Chronology of AD-Only Conversion Model Creation Relative to Test Evaluations (Unsoftened Audit Statement)

The AD-only conversion models were **NOT** pre-registered prior to test-set inspection. They are **post-hoc target re-specifications** created *after* multiple held-out test evaluations on the identical `splits.json` test cohort:

| Timestamp (Local) | Event / Artifact | Significance |
|---|---|---|
| `2026-10-28 00:13:33` | `server\data\splits.json` created | Locked 70/15/15 stratified train/val/test split (`SHA-256 = 0ba38509...`). |
| `2026-10-28 00:17–01:41` | Initial `exp09` / `exp10` training + `exp10_progression_results.md` | Frozen `stager_model.cbm`, `progression_gbm_MMSE_*`, and `progression_gbm_conv_{6,12,24}m.cbm` (trained on composite worsening `future_dx > anchor_dx`) evaluated on the held-out test set. **First ADNI test evaluation occurred on 2026-10-28.** |
| `2026-11-07` & `2026-11-29–30` | `investigate_t1_t1b.py` (`20:48`), `audit_model_a.py`, `evaluate_final_test_model_a.py` | Subsequent audits and journal tables evaluated on the identical held-out test set. |
| `2026-12-10 15:57:06` | `experiments\_private\split_manifest.csv` created | Frozen E00 split manifest (`SHA-256 = e83576e2...`). |
| `2026-12-10 16:42:44 – 17:08:55` | `E00_freeze` completed (`e00_frozen_results.json` at `17:07:51`; `CHECK.md` at `17:08:55`) | Frozen single-run test evaluation exposed `i_any_worsening_CN_MCI` weak `6m` AUROC (`0.6239`) and `12m` quintile non-monotonicity (`Q2 5.24% > Q3 2.83%`). |
| **`2026-12-10 17:17:19 – 17:20:33`** | **`conv_ad_only_mci_{6,12,24}m.cbm` & `conv_ad_only_cn_mci_{6,12,24}m.cbm` trained (`E00b_closeout` Part A)** | Created **43 days after** the first ADNI test evaluation (`2026-10-28`), **10–11 days after** the Nov 29–30 test runs, and **8–53 minutes after** `E00_freeze` completed test evaluation (`17:08:55`). `conversion_label_audit.csv` saved at `17:21:25`. |

**Mandatory disclosure for manuscript integrity:** Although all six `conv_ad_only_*.cbm` models were trained strictly on `train` with validation early stopping (`val`), fixed `exp10` hyperparameters, and zero hyperparameter tuning on `test`, the decision to construct AD-only targets and designate `(iii) AD-only MCI` as the primary conversion endpoint happened **retrospectively after observing test-set anomalies** under the original `any_worsening` label. Accordingly, the manuscript must explicitly describe the `(iii)`/`(ii)` AD-only endpoints as **post-hoc target clarifications/re-specifications prompted by label-definition auditing**, while retaining `(i) any_worsening` transparently as the original frozen pre-existing endpoint.
