# Verification Checklist (`E00f_final` — Final Data Fixes & Re-Run)

- **Script Executed:** [`run_all.py`](file:///D:/family/MiniProject/Allele%20Prediction/NetMAHIB_Paper/experiments/E00f_final/run_all.py) (`SHA-256 = 793a68376b58237a111a6e104104c318d45b20c199a6441396e56e3d27f0b9cb`, exited `0`, `100.19s`)
- **Pre-Specified Rules:** [`RULES.md`](file:///D:/family/MiniProject/Allele%20Prediction/NetMAHIB_Paper/experiments/E00f_final/RULES.md)
- **Repaired Dataset:** [`unified_visits_final.parquet`](file:///D:/family/MiniProject/Allele%20Prediction/NetMAHIB_Paper/experiments/E00f_final/data/unified_visits_final.parquet) (`SHA-256 = c6cb94dd58e7f30714ca320e49968ff0e20afdba52d6dcaf7e939b7894b1ed42`)
- **Single Source of Truth:** [`numbers_final.md`](file:///D:/family/MiniProject/Allele%20Prediction/NetMAHIB_Paper/experiments/E00f_final/results/numbers_final.md) and [`numbers_final.json`](file:///D:/family/MiniProject/Allele%20Prediction/NetMAHIB_Paper/experiments/E00f_final/results/numbers_final.json)
- **Paired Confirmation Report:** [`../E09_phase/CHECK.md`](file:///D:/family/MiniProject/Allele%20Prediction/NetMAHIB_Paper/experiments/E09_phase/CHECK.md) and [`../E09_phase/RESULTS_E09.md`](file:///D:/family/MiniProject/Allele%20Prediction/NetMAHIB_Paper/experiments/E09_phase/RESULTS_E09.md)

---

## 1. What Changed (Three Fixes Only, No Further Edits to Original Sources)

1. **Bug 1(a) — `sex` and `education_years` coalesced from `PTGENDER_demog` / `PTEDUCAT_demog`:**
   - **Before / After counts ([`part1_fixes_summary.csv`](file:///D:/family/MiniProject/Allele%20Prediction/NetMAHIB_Paper/experiments/E00f_final/results/part1_fixes_summary.csv)):** `sex` & `education_years` increased from `18,322 / 22,168` to **`22,168 / 22,168`** raw rows (`+3,846` rows) and from `18,322 / 21,055` to **`21,055 / 21,055`** filtered consultations (`+2,733` rows). Existing non-null `ADNIMERGE` values were preserved untouched.
2. **Bug 1(b) — `whole_brain_norm` & `hippo_combined_norm` ICV normalization across `mri_source`:**
   - **`whole_brain_norm`:** Replaced unnormalized `adnimerge` `WholeBrain` (`~1e6 mm^3`) with `WholeBrain / ICV` across **`2,524`** raw (`2,524` filtered) rows (`max_after = 1.1552`; zero values `> 10` remain).
   - **`hippo_combined_norm` (`mri_obs == 1`):** Recovered `Hippocampus / ICV` on **`2,281`** `adnimerge` fallback rows (`12,082 -> 14,363` raw; `11,110 -> 13,391` filtered), leaving `340` raw `mri_obs == 1` rows where `Hippocampus` itself is `NaN` in `ADNIMERGE`.
3. **Bug 1(c) — `FEATURE_TIERS['T4']` & `['T2b_MRI']` mapped to real parquet columns ([`part1_tier_feature_inventory.csv`](file:///D:/family/MiniProject/Allele%20Prediction/NetMAHIB_Paper/experiments/E00f_final/results/part1_tier_feature_inventory.csv)):**
   - All `10` mismatched regional MRI names exist in `unified_visits_final.parquet` and were mapped directly (`lh/rh_entorhinal_thickness -> *_combat`, `lh/rh_amygdala_norm -> Left/Right.Amygdala_norm`, `lh/rh_midtemporal_thickness -> *_middletemporal_thickness_combat`, `lh/rh_fusiform_thickness -> *_combat`, `lh/rh_precuneus_thickness -> *_combat`).
   - **True feature counts per tier:** `T1 = 4`, `T1b = 5`, `T2a = 7`, `T2b = 10`, `T3 = 15`, `T2b_MRI = 26` (`16 -> 26` active), **`T4 = 31` (`21 -> 31` active; zero `NaN`-only columns remain)**.
   - *Model feature list note:* Exact feature identifiers changed only for those `10` MRI columns in `T2b_MRI` and `T4` (plus downstream `+MRI` staging/forecasting ablations and unified `stager_model`); `T1`, `T1b`, `T2a`, `T2b`, `T3`, `Model B`, and `Conversion` feature lists did not change.
4. **200-Subject Audit of Repaired Columns ([`part1_200subj_repaired_audit.csv`](file:///D:/family/MiniProject/Allele%20Prediction/NetMAHIB_Paper/experiments/E00f_final/results/part1_200subj_repaired_audit.csv)):**
   - **`0 / 1,470`** disagreements for `sex`, **`0 / 1,470`** for `education_years`, **`0 / 1,003`** for `whole_brain_norm`, **`0 / 1,011`** recoverable `mri_obs == 1` `hippo_combined_norm` checks (`12` unrecoverable missing `Hippocampus`), and **`0 / 8,340`** across the `10` mapped `T4` columns vs raw `ADSP_PHC_T1_FS_15Aug2025.csv`.
5. **Key Analytic Shifts (`E00e -> E00f`):**
   - `T4` Macro-F1 rose from `0.7872` to **`0.7907 [0.7712, 0.8096]`** (`Acc = 0.7975`, `ECE = 0.0214`).
   - With all `31` MRI features and ICV-normalized volumes active, **`Staging: Isolated MRI (T2b+MRI vs T2b)`** (`+0.0302 [+0.0113, +0.0506]`, `p_perm = 0.0035`, **`p_Holm = 0.0175`**) and **`Staging: Multimodal (T4 vs T2b)`** (`+0.0317 [+0.0122, +0.0522]`, `p_perm = 0.0026`, **`p_Holm = 0.0156`**) became **Holm-significant** in the `staging` (`m = 6`) family, alongside `Staging: APOE in T1` (`+0.0598`, **`p_Holm = 0.0408`**). Meanwhile, `Staging: CSF (T3 vs T2b)` became non-significant (`+0.0140 [-0.0014, +0.0314]`, `p_perm = 0.0915`, `p_Holm = 0.1830`).

---

## 2. What Did NOT Change

- Original `server/`, `paper/`, `master_latex/`, `E00e_retrain/`, and [`unified_visits.parquet`](file:///D:/family/MiniProject/Allele%20Prediction/server/data/unified_visits.parquet) (`SHA-256 = e8812ddacbe2b01f5e78444dc76d25e2c6fda64324e3cc93196b4ed70c64bff7`) are untouched.
- Same `split_manifest.csv` (`SHA-256 = e83576e288b0785e658462ac85f4378ef35891799e8ab213e3b61edd4fc0ff2c`), `seed = 42`, `B = 1,000`, `P = 10,000`, hyperparameters, endpoints, and 4 Holm families (`m = 6, 13, 18, 10`).
- Sequence benchmark (`SEQ_COLS = ['entry_age', 'CDGLOBAL', 'MMSE', 'TOTSCORE', 'visit_month']`) is unaffected.
- Null findings remained intact: `APOE` in `T2b` (`+0.0005`, `p_Holm = 0.9561`), `Forecast 12m MMSE +MRI` (`p_Holm = 0.9749`) and `+Vitals` (`p_Holm = 1.0000`), and `CDGLOBAL` vs Persistence (`p_Holm >= 0.3393`).

---

## 3. Movements Greater Than Old `E00e` 95% CI Width

Per [`old_e00e_vs_new_e00f.md`](file:///D:/family/MiniProject/Allele%20Prediction/NetMAHIB_Paper/experiments/E00f_final/results/old_e00e_vs_new_e00f.md) (`24` headline rows):
- **Moved `> E00e CI width`:** **`0 / 24` rows**.
- **Moved outside `E00e` 95% CI:** **`0 / 24` rows** (largest move was `T1` `-0.0282` vs CI width `0.0882`, remaining well inside `[0.4172, 0.5054]`).

---

## 4. Decisions Needed Before Editing `paper/`

See [`../E09_phase/CHECK.md`](file:///D:/family/MiniProject/Allele%20Prediction/NetMAHIB_Paper/experiments/E09_phase/CHECK.md) Section 5 for the combined final list of decisions covering `E00f_final` and `E09_phase`.
