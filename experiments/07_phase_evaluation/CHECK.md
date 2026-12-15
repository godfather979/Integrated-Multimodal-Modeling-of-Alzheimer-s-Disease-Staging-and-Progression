# Verification Checklist (`E09_phase` — Phase-Based Enrollment-Cohort Confirmation)

- **Locked Pre-Specification:** [`PRESPEC.md`](file:///D:/family/MiniProject/Allele%20Prediction/NetMAHIB_Paper/experiments/E09_phase/PRESPEC.md) (`SHA-256 = 7d29fd87ddbd5d6853b36dc43eafa6f5fcdea453cc315f51414db27cee5e3e9d`, verified identical before & after execution)
- **Script Executed (Single-Shot Confirmation):** [`run_e09.py`](file:///D:/family/MiniProject/Allele%20Prediction/NetMAHIB_Paper/experiments/E09_phase/run_e09.py) (exited `0`, `320.77s`; **not re-run after inspecting confirmation outcomes**)
- **Full Report & LaTeX Snippet:** [`RESULTS_E09.md`](file:///D:/family/MiniProject/Allele%20Prediction/NetMAHIB_Paper/experiments/E09_phase/RESULTS_E09.md), [`table_e09_confirmation.tex`](file:///D:/family/MiniProject/Allele%20Prediction/NetMAHIB_Paper/experiments/E09_phase/latex/table_e09_confirmation.tex)
- **`paper/` Status:** Untouched.

---

## 1. What Changed vs. Main `E00f` Study (`Phase Split & Distribution Shift`)

- **Enrollment-Cohort Holdout (Not a Temporal Holdout):**
  - **Development (`ADNI1` + `ADNIGO`):** **`913`** participants (`9,431` filtered consultations), split `85/15` by `subject_id` into `dev_train` (`776` subj, `8,040` visits) and `dev_val` (`137` subj, `1,391` visits). Rollover `ADNI1/GO` participants contribute their later follow-up visits to Development.
  - **Confirmation (`ADNI2` + `ADNI3`):** **`1,440`** participants (`759 ADNI2` + `681 ADNI3`, `10,178` filtered consultations), zero overlap with Development.
  - **`ADNI4`:** `0` participants present (`0` consultations).
  - **Excluded Missing `ORIGPROT`:** `681` participants (`1,446` filtered consultations; `1,536` raw rows) placed in neither set and counted separately in [`phase_split_accounting.csv`](file:///D:/family/MiniProject/Allele%20Prediction/NetMAHIB_Paper/experiments/E09_phase/results/phase_split_accounting.csv).
- **Marked Distribution Shift ([`phase_distribution_shift.csv`](file:///D:/family/MiniProject/Allele%20Prediction/NetMAHIB_Paper/experiments/E09_phase/results/phase_distribution_shift.csv)):**
  - Development (`ADNI1/GO`) is older (`74.64 +/- 7.12` vs `71.70 +/- 7.25` yr), less female (`43.0%` vs `51.3%`), less cognitively normal at baseline (`24.8%` CN / `56.3%` MCI / `18.9%` AD vs `46.0%` CN / `40.3%` MCI / `13.8%` AD), and more AD-enriched (`26.8%` vs `15.5%` of visits). `ADNI3` also has **`0.0%` CSF** (`ADNI2`: `24.6%`) and lower MRI availability (`57.2%` vs `73.2%`).

---

## 2. What Did NOT Change

- **Data, Pipeline & Protocol Integrity:** Built strictly atop repaired [`unified_visits_final.parquet`](file:///D:/family/MiniProject/Allele%20Prediction/NetMAHIB_Paper/experiments/E00f_final/data/unified_visits_final.parquet); zero changes to hyperparameters, feature tiers (`T1=4..T4=31`), `seed=42`, `B=1000`, `P=10000`, or `PRESPEC.md`.
- **Sequence Exclusion:** BiLSTM/GRU sequence models were excluded from `E09` per `PRESPEC.md`.
- **No Unapproved Re-runs:** `dev_train`/`dev_val` training + calibration ran once, Confirmation (`ADNI2/3`) evaluated once, and `paper/` was never touched.

---

## 3. Movements `> E00f` 95% CI Width (`E00e -> E00f` vs `E00f -> E09`)

- **In `E00f_final` (`E00e -> E00f` main test):** **`0 / 24`** headline numbers moved by more than the `E00e` 95% CI width (`0 / 24` outside old CI).
- **Between `E00f` Random Test Split and `E09` Enrollment-Cohort Confirmation (`ADNI2+3`):**
  - Staging `T2b` and `T4` dropped outside their `E00f` 95% CIs (`T2b`: `0.7623 -> 0.7189`, `-0.0434` vs `0.0443` CI width; `T4`: `0.7907 -> 0.7160`, `-0.0747` > `0.0384` CI width!).
  - Primary AD-only MCI `12m` & `24m` conversion AUROC also shifted lower (`12m`: `0.8590 -> 0.7885`, `-0.0705` vs `0.0855` CI width; `24m`: `0.8397 -> 0.7624`, `-0.0773` vs `0.1104` CI width), reflecting protocol composition shift (`ADNI3` `0%` CSF, younger/more CN cohort) and fewer ADNI1/GO training subjects (`913` vs `2,124` in 70% random split).
  - By contrast, `Model B` MAEs transferred tightly (`MMSE@12m`: `1.4702 -> 1.4929`, `MMSE@24m`: `1.5561 -> 1.4499`).

---

## 4. Which Claims Replicated and Which Did NOT (`PRESPEC.md` Rules)

Per [`e09_replication_summary.csv`](file:///D:/family/MiniProject/Allele%20Prediction/NetMAHIB_Paper/experiments/E09_phase/results/e09_replication_summary.csv) and [`e09_confirmation_holm_m8.csv`](file:///D:/family/MiniProject/Allele%20Prediction/NetMAHIB_Paper/experiments/E09_phase/results/e09_confirmation_holm_m8.csv) (none flagged `<30` events or `<50` subjects in confirmatory `C1`–`C3` or `<100` subjects in `C4`):

### Replicated
- **`C2` — Longitudinal Forecasting vs. Persistence (`4 / 4` contrasts replicated, all `p_Holm = 0.00080` in `m = 8`):**
  - `MMSE @ 12m` (`N = 3,199, 915 subj`): MAE `1.4929` vs Pers `1.6633`, $\Delta = -0.1705\ [-0.2128, -0.1265]$, $p_{\text{Holm}} = 0.00080$.
  - `MMSE @ 24m` (`N = 2,826, 864 subj`): MAE `1.4499` vs Pers `1.6154`, $\Delta = -0.1654\ [-0.2246, -0.1123]$, $p_{\text{Holm}} = 0.00080$.
  - `TOTSCORE (ADAS11) @ 12m` (`N = 2,321, 911 subj`): MAE `2.7568` vs Pers `2.9924`, $\Delta = -0.2356\ [-0.3206, -0.1433]$, $p_{\text{Holm}} = 0.00080$.
  - `TOTSCORE (ADAS11) @ 24m` (`N = 2,019, 855 subj`): MAE `2.8159` vs Pers `3.1164`, $\Delta = -0.3005\ [-0.4239, -0.1935]$, $p_{\text{Holm}} = 0.00080$.
  - *Conformal calibration ([`e09_conformal_coverage.csv`](file:///D:/family/MiniProject/Allele%20Prediction/NetMAHIB_Paper/experiments/E09_phase/results/e09_conformal_coverage.csv)):* Validation-fitted Mondrian 90% intervals transferred well for `MMSE` (`88.93%–90.03%`) and `TOTSCORE` (`91.23%–91.38%`), whereas `CDGLOBAL` undercovered (`79.67%–86.81%`).
- **`C3` — Primary Conversion (`3 / 4` contrasts replicated):**
  - `12m vs Stage+MMSE_LogReg` (`N = 2,152`, `ev = 198`, `538 subj`): AUROC `0.7885` vs `0.7001`, $\Delta = +0.0884\ [+0.0495, +0.1289]$, $p_{\text{Holm}} = 0.00080$. (**Replicated**)
  - `12m vs Stage_only_LogReg`: $\Delta = +0.2885\ [+0.2567, +0.3191]$, $p_{\text{Holm}} = 0.00080$. (**Replicated**)
  - `24m vs Stage_only_LogReg` (`N = 1,529`, `ev = 258`, `446 subj`): AUROC `0.7624` vs `0.5000`, $\Delta = +0.2624\ [+0.2368, +0.2883]$, $p_{\text{Holm}} = 0.00080$. (**Replicated**)
  - *(Note: Secondary CN+MCI AD-only conversion achieved `AUROC = 0.8714` at both 12m and 24m, `ECE = 0.0041` and `0.0201`, `BSS = +0.1762` and `+0.2617`.)*
- **`C1` Partial Sub-Check (`ECE_T3`):** `T3` `ECE = 0.0387 <= 0.05` (and `T2b` `ECE = 0.0317 <= 0.05`), though overall `C1_T2b` and `C1_T4` failed the combined replication rule below.

### Did NOT Replicate
- **`C1_T2b` & `C1_T4` (Staging CI overlap & `ECE <= 0.05` at `T2b..T4`) — DID NOT REPLICATE:**
  - Neither `T2b` (`0.7189 [0.7045, 0.7324]` vs `E00f` `[0.7391, 0.7834]`) nor `T4` (`0.7160 [0.7032, 0.7280]` vs `E00f` `[0.7712, 0.8096]`) overlapped the original `E00f` 95% CIs (`CN` recall dropped from `0.868/0.838` to `0.655/0.658`).
  - Additionally, `T4` `ECE = 0.0741` exceeded the `<= 0.05` threshold under protocol shift (`dev_val` temperature `T = 0.6812` fitted on ADNI1/GO proved overconfident when applied to `ADNI2/3` where `ADNI3` lacks CSF and has `57.2%` MRI).
- **`C3_MCI_24m_Stage+MMSE_LogReg` — DID NOT REPLICATE:**
  - At `24m`, Primary `AD-only (MCI)` achieved `AUROC = 0.7624 [0.7368, 0.7883]` vs `Stage+MMSE_LogReg = 0.7437` ($\Delta = +0.0186\ [-0.0179, +0.0579]$, $p_{\text{perm}} = 0.41306$, $p_{\text{Holm}} = 0.41306$). Under `ADNI2/3` shift, full tabular `Model B` improved 12-month conversion discrimination over `Stage+MMSE` ($+0.0884$, $p_{\text{Holm}} = 0.00080$) but did **not** statistically outperform baseline `MMSE` at `24m`.

### `C4` Modality Contrasts (Reported Without Significance Threshold; All `>= 100` Subjects)
- **`MRI (T4 vs T2b)` [`N = 6,911`, `1,419 subj`]:** Reproduced positive direction ($\Delta = +0.0335\ [+0.0235, +0.0429]$, $p_{\text{perm}} = 0.0001$, matching `E00f` $+0.0317$).
- **`APOE (T1 vs T1_noAPOE)` [`N = 10,178`, `1,440 subj`]:** Reproduced positive direction ($\Delta = +0.0996\ [+0.0762, +0.1230]$, $p_{\text{perm}} = 0.0001$, matching `E00f` $+0.0598$).
- **`CSF (T3 vs T2b)` [`N = 1,671`, `687 subj`]:** Negative point estimate in Confirmation ($\Delta = -0.0121\ [-0.0229, -0.0020]$, $p_{\text{perm}} = 0.0221$; `E00f` was $+0.0140$, $p_{\text{Holm}} = 0.1830$), confirming no reliable CSF staging gain over `T2b` across cohorts.

---

## 5. Decisions You Must Make Before Editing `paper/`

1. **Adopt [`E00f_final/results/numbers_final.json`](file:///D:/family/MiniProject/Allele%20Prediction/NetMAHIB_Paper/experiments/E00f_final/results/numbers_final.json) as the Definitive Single Source of Truth:**
   - All prior experimental runs (`E00`, `E00b`, `E00c`, `E00e`) are now superseded by `E00f_final` (`3` data fixes applied cleanly on top of fixed APOE; zero remaining experimental reruns planned).
2. **Feature Counts in Manuscript:**
   - Confirm updating the paper text/tables to state true active feature counts: `T1 = 4`, `T1b = 5`, `T2a = 7`, `T2b = 10`, `T3 = 15`, `T2b_MRI = 26`, **`T4 = 31`** (with explicit note of the 10 column-name mappings from `constants.py` to ADSP `_combat`/`Left|Right.Amygdala_norm` columns).
3. **Manuscript Framing of Main Staging Modality Results (`E00f` `staging` `m = 6`):**
   - Report that once MRI features are properly ICV-normalized and all 31 columns are mapped, MRI staging (`T2b+MRI vs T2b` $+0.0302$, $p_{\text{Holm}} = 0.0175$; `T4 vs T2b` $+0.0317$, $p_{\text{Holm}} = 0.0156$) and sparse-tier APOE (`T1 vs T1_noAPOE` $+0.0598$, $p_{\text{Holm}} = 0.0408$) are **Holm-significant**, whereas CSF (`T3 vs T2b`, $p_{\text{Holm}} = 0.1830$) is non-significant.
4. **Manuscript Integration & Framing of `E09_phase` (Confirmation Results + Failures):**
   - Explicitly label `E09` as an **enrollment-cohort holdout (`ADNI1/GO` -> `ADNI2/3`)**, not a pure calendar/temporal holdout (because ADNI1/GO rollovers contribute follow-up visits to Development), and report honestly:
     - **What generalized:** Longitudinal forecasting (`C2` 4/4 `MMSE` & `TOTSCORE` vs Persistence at 12m/24m, `p_Holm = 0.00080`), 90% conformal coverage for `MMSE`/`TOTSCORE`, 12-month primary MCI-to-AD conversion over `Stage+MMSE` (`p_Holm = 0.00080`), and modality directions for `MRI` and `APOE` (`C4`).
     - **What failed under cohort shift:** `T2b` and `T4` staging `Macro-F1` dropped (~4–7 pp, non-overlapping CIs), `T4` calibration miscalibrated (`ECE = 0.0741 > 0.05`), and 24-month `MCI-to-AD` conversion did not significantly beat `Stage+MMSE` ($\Delta = +0.0186$, $p_{\text{Holm}} = 0.4131$). Use [`phase_distribution_shift.csv`](file:///D:/family/MiniProject/Allele%20Prediction/NetMAHIB_Paper/experiments/E09_phase/results/phase_distribution_shift.csv) in Discussion to explain why (higher CN proportion, younger entry, `ADNI3` 0% CSF & lower MRI).
5. **Proceed to `paper/` Update:**
   - Once you approve Decisions 1–4, authorize replacing the numbers, tables, `Fig03` (verify if `Fig03` needs refreshing for `sex`/`education` or only consultation-unit APOE already fixed — `Fig03` shows MMSE/CDRSB/Age/APOE/visits/intervals, NONE of which used `sex`, `education_years`, or `T4` MRI!), and adding the `E09` subsection + [`table_e09_confirmation.tex`](file:///D:/family/MiniProject/Allele%20Prediction/NetMAHIB_Paper/experiments/E09_phase/latex/table_e09_confirmation.tex) into `paper/main.tex`.
