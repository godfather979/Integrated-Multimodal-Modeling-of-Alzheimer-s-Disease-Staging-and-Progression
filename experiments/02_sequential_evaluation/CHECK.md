# CHECK.md — E00b_closeout Verification & Decision Report

## 1. What Was Run
- **Script:** `D:\family\MiniProject\Allele Prediction\NetMAHIB_Paper\experiments\E00b_closeout\run.py`
  - **SHA-256:** `bc574887d2324a7ace79aeeea59ec0d94c73f369d21aa2f1db138cdbda2b5174`
- **Executions:**
  1. Initial run (`task-10816`) completed **Part A** in full (saved all 4 Part A CSVs + 6 AD-only CatBoost weights in `experiments\_private\e00b_weights\`), exiting before Part B due to a missing `CatBoostRegressor` import (fixed).
  2. Resumed run (`--resume-from-b`, `task-10825`) loaded Part A CSVs cleanly, verified 12m tie counts, and completed **Parts B, C, E, D, F** to exit code `0` in `1272.51 s`.
- **Frozen Split & Seed:** `seed=42`, `B=1,000` patient-cluster bootstraps, `P=10,000` cluster permutations; `experiments\_private\split_manifest.csv` (`SHA-256 = e83576e288b0785e658462ac85f4378ef35891799e8ab213e3b61edd4fc0ff2c`).
- **Workspace Safety Check:** Zero files inside `paper\` were modified (`main.tex` and `Table01..12.tex` unchanged; all predictions stored strictly inside `experiments\_private\`).

---

## 2. Cohort Definitions Verified
- **Master ADNI Partition (`unified_visits.parquet` + `splits.json`):** `22,168` raw visits / `21,055` time-axis valid-DX visits across `3,034` subjects (`Train: 2,123 subj / 14,871 visits`; `Val: 455 subj / 3,162 visits`; `Test: 456 subj / 3,022 visits` [`1,195 CN`, `1,237 MCI`, `590 AD`]). Zero subject overlap across splits asserted in code.
- **Conversion Label Code (`server\experiments\exp10_progression.py`, lines 193–196 & 537–538):**
  - `converted = int(future_dx > anchor_dx)` applied to `anchor_dx < 3` (`CN=1` or `MCI=2`) with non-missing `anchor_dx` and `anchor_MMSE`.
  - **Does `CN -> MCI` count as conversion?** **YES** (`2 > 1 -> converted = 1`). Thus the frozen `E00` conversion endpoint is composite clinical worsening (`i_any_worsening_CN_MCI`), not exclusively incident AD dementia.
- **Three Tested Conversion Definitions (`E00b` Part A):**
  1. `i_any_worsening_CN_MCI`: `anchor_dx in {1, 2}`, event = `future_dx > anchor_dx` (`6m N=864 [46 ev, 195 subj]`; `12m N=1,239 [109 ev, 277 subj]`; `24m N=937 [143 ev, 217 subj]`).
  2. `ii_AD_only_CN_MCI`: identical `CN+MCI` anchors, event = `future_dx == 3` (`6m N=864 [28 ev]`; `12m N=1,239 [77 ev]`; `24m N=937 [109 ev]`).
  3. `iii_AD_only_MCI_only`: `MCI` subset (`anchor_dx == 2`), event = `future_dx == 3` (`6m N=527 [25 ev, 134 subj]`; `12m N=707 [74 ev, 165 subj]`; `24m N=523 [109 ev, 130 subj]`).
- **Sequence Windows (`Part E`):** `N=2,130` held-out test 3-visit windows (`350` subjects), comparing `next_visit` (predict `DX_t` from `[t-3, t-2, t-1]` without `DIAGNOSIS`) and `current_visit` (predict `DX_t` including current-visit predictors without `DIAGNOSIS`), plus `Persistence_prev_DX` (`DX_{t-1}`).

---

## 3. Key Numbers Verified

### Part A — Conversion Label Audit (Test Split)
- **Discrimination & Calibration:**
  - `6m`: `any_worsening` AUROC `0.6239 [0.5357, 0.7087]` (`PR-AUC=0.1158`, `BSS=+0.0089`, `ECE=0.0111`) vs `AD-only CN+MCI` `0.8041 [0.7131, 0.8899]` (`PR-AUC=0.1597`, `BSS=+0.0575`) vs `AD-only MCI` `0.7826 [0.6931, 0.8752]` (`PR-AUC=0.1490`, `BSS=+0.0216`).
  - `12m`: `any_worsening` AUROC `0.7615 [0.7031, 0.8188]` (`PR-AUC=0.3576`, `BSS=+0.1379`, `ECE=0.0198`) vs `AD-only CN+MCI` `0.8906 [0.8569, 0.9241]` (`PR-AUC=0.4290`, `BSS=+0.2187`) vs `AD-only MCI` `0.8503 [0.8056, 0.8947]` (`PR-AUC=0.4548`, `BSS=+0.2036`).
  - `24m`: `any_worsening` AUROC `0.8111 [0.7564, 0.8611]` (`PR-AUC=0.5112`, `BSS=+0.2088`, `ECE=0.0221`) vs `AD-only CN+MCI` `0.9110 [0.8754, 0.9416]` (`PR-AUC=0.5885`, `BSS=+0.3104`) vs `AD-only MCI` `0.8299 [0.7752, 0.8852]` (`PR-AUC=0.5952`, `BSS=+0.2434`).
- **Paired Baselines:** Under `AD-only` `(ii)` and `(iii)`, CatBoost significantly beats both `Stage+MMSE_LogReg` (`+0.0361` to `+0.0966`, raw `p=0.0002..0.0430`) and `Stage_only_LogReg` (`+0.1579` to `+0.3503`, `p<=0.0007`) at all horizons; however, after Holm-Bonferroni (`18` tests), `ii@6m`, `iii@6m`, `i@12m`, and `ii@24m` vs `Stage+MMSE_LogReg` sit at `holm=0.082–0.086`. Under `i_any_worsening@6m`, `Stage+MMSE_LogReg` (`0.6536`) is numerically higher than the GBM (`0.6239`, `delta=-0.0297, p=0.4310`).
- **12m `Q2 (5.24%) > Q3 (2.83%)` Non-Monotonicity Explained (`conversion_label_audit.md`):** In `i_any_worsening@12m`, all `26` events across `Q1–Q3` (`6/248`, `13/248`, `7/247`) are `CN` worsenings (`ev_MCI=0` in `Q1–Q3`). From `Q2` to `Q3`, `CN` share falls (`157/248 -> 113/247`) while zero-event low-risk `MCI` anchors rise (`91 -> 134`), pulling `Q3`'s pooled rate down. Under `iii_AD_only_MCI_only` at `12m`, quintiles are strictly monotonic (`0.00% -> 0.71% -> 4.96% -> 15.60% -> 30.99%`; JT `z=8.21, p=1.08e-16`).

### Part B — Validation-Only Model Selection (`VAL_ONLY`)
- **Staging `T2b` (`N=3,162 / 455`):** `stager_model` (31 feat) **Macro-F1 = `0.7586 [0.7369, 0.7799]`** (`ECE=0.0204`) vs `stager_model_v2` (17 feat) `0.7429 [0.7216, 0.7635]` (`ECE=0.0351`).
- **Staging `T4` (`N=3,162 / 455`):** `stager_model` `0.7638 [0.7444, 0.7836]` (`ECE=0.0218`) vs `stager_model_v2` `0.7652 [0.7424, 0.7847]` (`ECE=0.0229`).
- **MMSE Forecasting (`VAL_ONLY`):**
  - `6m` (`N=785 / 248`): `exp10` level `1.5360 [1.3744, 1.6963]` vs `v2` delta `1.5169 [1.3790, 1.6514]` (`Pers=1.6828`).
  - `12m` (`N=1,177 / 283`): `exp10` level **`1.5492 [1.4067, 1.6990]`** vs `v2` delta `1.5707 [1.4417, 1.7069]` (`Pers=1.7298`).
  - `24m` (`N=918 / 249`): `exp10` level **`1.7051 [1.5100, 1.9274]`** vs `v2` delta `1.7448 [1.5516, 1.9546]` (`Pers=1.9662`).
- *Zero test metrics were computed for `v2` candidates.*

### Part C — Tier-Specific vs Unified Masking (`Test N=3,022 / 456`)
- `T1 (4 feat, reused stager_T1.cbm)`: Tier-specific F1 **`0.3765 [0.3325, 0.4203]`** (`Acc=0.4120, ECE=0.0228, T=0.6990`) vs Unified masked `0.1889` (`ECE=0.0999`).
- `T1b (5 feat, reused stager_T1b.cbm)`: Tier-specific F1 **`0.5692 [0.5354, 0.6039]`** (`Acc=0.5678, ECE=0.0265, T=0.9620`) vs Unified masked `0.1889` (`ECE=0.2851`).
- `T2a (7 feat, T=0.5626)`: `0.7484 [0.7265, 0.7713]` (`ECE=0.0231`) vs Unified `0.7496` (`ECE=0.0280`).
- `T2b (10 feat, T=1.0268)`: **`0.7660 [0.7451, 0.7881]`** (`ECE=0.0101`) vs Unified `0.7563` (`ECE=0.0206`).
- `T3 (15 feat, T=0.9908)`: **`0.7704 [0.7502, 0.7933]`** (`ECE=0.0183`) vs Unified `0.7549` (`ECE=0.0191`).
- `T4 (31 feat, T=0.8554)`: `0.7725 [0.7526, 0.7930]` (`ECE=0.0192`) = Unified `0.7725` (`ECE=0.0192`).

### Part D & E — Sequence Paired Tests & Multiplicity (`multiplicity_consistency.csv`)
- **`current_visit` (`N=2,130 / 350`):** `BinaryMask BiLSTM` (`86.24%`) significantly beats `ZeroFill` (`84.69%`, `+1.55%`, `holm=0.0030`) and `Sentinel` (`84.41%`, `+1.83%`, `holm=0.0030`); `CatBoost_NativeNaN` (`86.53%`) significantly beats both `ZeroFill` (`+1.83%`, `holm=0.0030`) and `Sentinel` (`+2.11%`, `holm=0.0030`), and is comparable to `BinaryMask BiLSTM`.
- **`next_visit` (`N=2,130 / 350`):** `ZeroFill BiLSTM` (`84.37%`), `BinaryMask BiLSTM` (`84.32%`), and `CatBoost_NativeNaN` (`83.90%`) show no significant differences (`holm=0.91–1.00`). `BinaryMask` vs `Sentinel` (`+1.13% [+0.09%, +2.23%]`, raw `p=0.0467`) becomes non-significant after Holm (`holm=0.1868`).
- **Persistence dominates sequence DX (`90.61%` vs `83.90%` / `86.53%`, `holm <= 0.0030`):** Because consecutive ADNI visits stay in the same diagnostic stage `90.61%` of the time while sequence models withhold `DIAGNOSIS` to avoid leakage.

---

## 4. Surprises, Discrepancies & Multiplicity Flags
1. **Unified-Model Collapse on `T1` and `T1b`:** Masking `MMSE` at test time in the unified 31-feature `stager_model.cbm` collapses predictions to 100% `CN` (`Macro-F1=0.1889` at both `T1` and `T1b`), because `stager_model.cbm` rarely saw missing `MMSE` during training. Dedicated tier-specific models recover `T1` (`0.3765 [0.3325, 0.4203]`) and `T1b` (`0.5692 [0.5354, 0.6039]`, ECE dropping from `0.2851` to `0.0265`).
2. **8 Statistical Inference Disagreements across 45 Contrasts (`multiplicity_consistency.csv`):**
   - **1 `CI` vs raw `p_perm` disagreement:** `Staging: Isolated MRI (T2b+MRI vs T2b) [mri_obs==1]` has cluster CI `[+0.0014, +0.0396]` (excludes 0) but raw `p_perm = 0.0515` (`holm = 0.1545`).
   - **7 additional `CI` vs `p_Holm` disagreements (nominal `p<0.05`, `holm >= 0.05`):**
     - `Staging: Multimodal (T4 vs T2b) [mri_obs==1]`: `p=0.0126`, `holm=0.0504` (borderline non-significant after Holm!).
     - `CDGLOBAL@24m vs Persistence`: `delta=-0.0137 [-0.0267, -0.0020]`, `p=0.0284`, `holm=0.1420` (no longer beats persistence after Holm — `MMSE@12m/24m` and `TOTSCORE@12m/24m` remain robust at `holm <= 0.0198`).
     - `4` conversion contrasts vs `Stage+MMSE_LogReg` (`ii@6m`, `iii@6m`, `i@12m`, `ii@24m`): `p=0.0164–0.0430` -> `holm=0.0820–0.0860`.
     - `next_visit: BinaryMask BiLSTM vs Sentinel BiLSTM`: `p=0.0467` -> `holm=0.1868`.
3. **`CN -> MCI` Ambiguity in Conversion Risk:** Calling `i_any_worsening_CN_MCI` "AD conversion" would be inaccurate because `CN -> MCI` transitions are included and drive the non-monotonic `12m Q2 > Q3` dip and weak `6m` AUROC (`0.6239`).

---

## 5. Decisions Required From Author Before Editing `paper\`
1. **Conversion Target Definition:** In `paper\`, should we (a) retain `any_worsening (CN+MCI)` while explicitly relabeling it *"Diagnostic Worsening (`CN->MCI/AD` or `MCI->AD`)"* and adding `AD-only` `(ii)/(iii)` alongside it, OR (b) adopt `iii_AD_only_MCI_only` / `ii_AD_only_CN_MCI` as the primary endpoint?
2. **Validation Model Selection (Part B):** Confirm retaining E00 frozen models (`stager_model.cbm` + `exp10` level `progression_gbm_*`), given `stager_model` beats `v2` at `T2b` (`0.7586` vs `0.7429`) and `exp10` beats `v2` at `12m`/`24m` MMSE (`1.5492`/`1.7051` vs `1.5707`/`1.7448`).
3. **Staging Architecture (Part C):** Confirm switching `Table05` / Methods from unified masking to **tier-specific CatBoost models (`T1..T4`)** (which eliminate the `0.1889` collapse at `T1`/`T1b` and tighten `T2b` ECE from `0.0206` to `0.0101`).
4. **Holm-Corrected Significance Reporting (Part D):** Confirm reporting Holm-adjusted $p$-values alongside raw cluster CIs, which moves `T4 vs T2b (mri_obs==1)` (`holm=0.0504`) and `CDGLOBAL@24m vs Persistence` (`holm=0.1420`) into the non-significant / borderline column while keeping `MMSE@12m/24m`, `TOTSCORE@12m/24m`, `current_visit` masking, and AD-only conversion vs `Stage-only` clearly significant.
