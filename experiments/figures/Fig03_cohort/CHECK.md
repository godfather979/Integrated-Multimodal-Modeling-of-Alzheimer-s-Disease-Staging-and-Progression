# CHECK.md — `Fig03_cohort` Generation & Verification Report (Updated for TASK FIG03b)

## 1. What Was Run & Files Produced
- **Script:** `D:\family\MiniProject\Allele Prediction\NetMAHIB_Paper\experiments\figures\Fig03_cohort\make_fig.py`
- **Source data:** `server\data\unified_visits.parquet` filtered strictly to `exclude_time_axis == 0` and non-null `DIAGNOSIS` (`N = 21,055` consultations across `3,034` participants).
- **Outputs (`experiments\figures\Fig03_cohort\`):**
  - `make_fig.py` (reproducible generator + strict audit)
  - `data\fig3_data.csv` (`70` aggregate summary rows only; **zero participant IDs**, zero per-subject rows; privacy regex scan for `\d{3}_S_\d{4}` = `False`)
  - `Fig3.pdf` (vector PDF, exact `174.0 x 118.0 mm`, TrueType Arial embedded: `ArialMT`, `Arial-BoldMT`)
  - `Fig3.png` (300 dpi raster: `2,055 x 1,393 px`, `173.99 mm` width)
  - `caption.tex` (journal-compliant caption starting `\textbf{Fig. 3}`, no punctuation after number, no final period; specifies exact unit of analysis per panel: consultation for **a–c**, unique participant at baseline for **d–e**, consecutive visit pair for **f**; explains `N = 18,009` vs `18,021` and reports genotype-missing counts)
- **Privacy & Isolation Check:** Zero files from `experiments\_private\` were accessed or copied; zero files in `paper\` were modified.

---

## 2. Part 3 Updates to Fig. 3 (Panel d & Caption)
- **Panel d (Updated):** Corrected `APOE` $\varepsilon4$ carrier prevalence **per participant at baseline** among participants with an observed genotype (`true_genotype_to_apoe4_count` handling `/`, `_`, `,`, whitespace + `ADNIMERGE APOE4` fallback), stratified by baseline diagnosis (`B = 1,000` bootstrap CIs, `seed = 42`):
  - **CN:** `32.7%` (`32.65%`, `368 / 1,127`, 95% CI `[29.8%, 35.5%]`; `101` missing out of `1,228`)
  - **MCI:** `48.9%` (`48.91%`, `627 / 1,282`, 95% CI `[46.1%, 51.7%]`; `78` missing out of `1,360`)
  - **AD:** `66.7%` (`66.75%`, `281 / 421`, 95% CI `[62.5%, 71.3%]`; `25` missing out of `446`)
  - **Missing genotype totals:** `204 / 3,034` unique participants (`6.72%`) and `337 / 21,055` filtered consultations (`1.60%`).
- **Panel f Interval Count (`18,009` vs `18,021`):** `21,055` filtered rows across `3,034` participants yield `21,055 - 3,034 = 18,021` theoretical consecutive slots, but `12` consultations (across `12` distinct participants, `visit = NaN`) carry `visit_month = NaN` while having `exclude_time_axis == 0`, leaving `18,009` valid consecutive intervals.

---

## 3. Verification Against Target Numbers (`PASS` vs `MISMATCH` — Data Unadjusted)

| Check | Expected Target | Observed in Filtered Parquet | Status | Origin / Explanation (`E00d_apoe_trace`) |
|---|---:|---:|---|---|
| `N_CN` / `N_MCI` / `N_AD` | `8,425 / 8,363 / 4,267` | `8,425 / 8,363 / 4,267` | **PASS** | Exact match (`sum = 21,055`, `3,034` subj.) |
| `MMSE` mean ± SD (`CN / MCI / AD`) | `29.0±1.2 / 27.6±2.2 / 22.3±4.5` | `29.03±1.22 / 27.56±2.18 / 22.29±4.52` | **PASS** | Raw `MMSE` (`n = 4,811 / 5,734 / 2,882`) |
| `APOE e4` (**bl subj., corrected obs.**) | `23.2% / 37.7% / 59.8%` | **`32.7% / 48.9% / 66.7%`** | **MISMATCH** | **Unit & denominator difference:** `32.7 / 48.9 / 66.7` is per baseline participant among observed corrected genotypes (`n = 1,127 / 1,282 / 421`); legacy `23.2 / 37.7 / 59.8` was per-consultation `ADNIMERGE APOE4` treating `3,291` `NaN`s as `0` |
| `APOE e4` (`all-cons. NaN=0` legacy) | `23.2% / 37.7% / 59.8%` | `23.20% / 37.67% / 59.81%` | **PASS** | Exact match to legacy `Table02.tex` (`NaN >= 1 -> False`) |
| Visits/participant median & mean ± SD | `6.0`, `6.94 ± 4.99` | `6.0`, `6.94 ± 4.99` | **PASS** | Across `3,034` participants |
| Single-visit participants (`vc == 1`) | `12.9%` | **`2.97%` (`90 / 3,034`)** | **MISMATCH** | Hardcoded literal `392 (12.9%)` in `make_numbers.py:606` (`table_visit_distributions.tex`), not reproduced by any cohort subset (`0%` raw, `2.97%` filtered) |
| Participants with `>10` visits (`vc > 10`) | `18.4%` | **`19.68%` (`597 / 3,034`)** | **MISMATCH** | Hardcoded literal `558 (18.4%)` in `make_numbers.py:610` (`table_visit_distributions.tex`), vs true `19.68%` (`597 / 3,034`) |
| Follow-up `1–3 mo` (`1 <= dt <= 3`) | `24.9%` | `24.87%` (`4,479 / 18,009`) | **PASS** | Matches `24.9%` (`4,479`) |
| Follow-up `6 mo` / `12 mo` | `40.7%` / `17.3%` | `40.68%` / `17.31%` *(exact)* | **PASS / NOTE** | Exact `dt==6` (`7,326 = 40.7%`) and `dt==12` (`3,117 = 17.3%`) match; binned Panel f `4–8 mo = 45.2%`, `9–12 mo = 20.9%` |
| Follow-up `13–24 mo` | — | `6.38%` (`1,149 / 18,009`) | **INFO** | Completes partition of `18,009` consecutive intervals |
| Follow-up `>24 mo` (`dt > 24`) | `11.2%` | **`2.57%` (`463 / 18,009`)** | **MISMATCH** | Hardcoded literal `2,026 (11.2%)` in `make_numbers.py:610` (`18,021 - 7,326 - 3,117 - 4,479 - 1,073`), vs true `2.57%` (`463 / 18,009`) |
