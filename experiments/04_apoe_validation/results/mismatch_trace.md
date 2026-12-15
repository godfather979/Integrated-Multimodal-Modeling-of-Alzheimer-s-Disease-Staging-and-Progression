# Part 1 — Origin Trace of Cohort Mismatches & `18,021` vs `18,009` Interval Difference

## 1(a) Where `12.9%` Single-Visit, `18.4%` >10 Visits, and `11.2%` >24-Month Intervals Came From

- **Exact Source in Codebase:**
  - `research_paper\scripts\make_numbers.py`, lines 594–618 (`def write_table_visit_distributions()`), which generated `combined_papers_staging\paper_B_research_paper_v2\tables\table_visit_distributions.tex` (`research_paper\tables\table_visit_distributions.tex`) and was subsequently prose-copied into `NetMAHIB_Paper\paper\main.tex` line 163.
  - Inside `make_numbers.py` lines 606–610, those distribution counts are **hardcoded LaTeX string literals**, NOT computed programmatically from any `.parquet` or `.csv` file:
    - `1 Visit (Cross-Sectional Only)`: `392 (12.9%)`
    - `2--3 Consultations`: `684 (22.5%)`
    - `4--6 Consultations`: `758 (25.0%)`
    - `7--10 Consultations`: `642 (21.2%)`
    - `> 10 Consultations`: `558 (18.4%)`
    - `> 24 Months`: `2,026 (11.2%)` (alongside `18--24 Months = 1,073 [6.0%]`, formed so `7,326 + 3,117 + 4,479 + 1,073 + 2,026 = 18,021`).
  - Meanwhile, the sibling figure script `research_paper\scripts\make_new_figures.py` lines 199–230 (`gen_visit_distribution(df)`) actually computed histograms from `df[df["exclude_time_axis"] == 0]` dynamically and did NOT emit `392`, `558`, or `2,026`.

- **Reproducibility Check Across ADNI Subsets (`results\cohort_subset_audit.csv`):**
  Re-running visit-count and interval tabulations on every plausible ADNI subset **never reproduces** `12.9%`, `18.4%`, or `11.2%`:

| Subset | Rows | Subj | 1-Visit (`%`) | 2–3 | 4–6 | 7–10 | `>10` Visits (`%`) | Med / Mean±SD | Intervals (`>24 mo %`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| Hardcoded `table_visit_distributions.tex` | — | 3,034 | 392 (`12.9%`) | 684 | 758 | 642 | 558 (`18.4%`) | `6.0` / `6.94 ± 4.99` | 18,021 (`2,026 = 11.2%`) |
| `raw_parquet_22168` | 22,168 | 3,034 | **0 (`0.00%`)** | 948 | 667 | 745 | **674 (`22.21%`)** | `6.0` / `7.31 ± 5.15` | 18,009 (`463 = 2.57%`) |
| `exclude_time_axis_0_all` (`21,055`) | 21,055 | 3,034 | **90 (`2.97%`)** | 887 | 718 | 742 | **597 (`19.68%`)** | `6.0` / `6.94 ± 4.99` | 18,009 (`463 = 2.57%`) |
| `filtered_time_axis_dx_21055` | 21,055 | 3,034 | **90 (`2.97%`)** | 887 | 718 | 742 | **597 (`19.68%`)** | `6.0` / `6.94 ± 4.99` | 18,009 (`463 = 2.57%`) |
| `filtered_with_visit_month_21043` | 21,043 | 3,034 | **90 (`2.97%`)** | 887 | 719 | 745 | **593 (`19.55%`)** | `6.0` / `6.94 ± 4.99` | 18,009 (`463 = 2.57%`) |
| `in_4visit_window_1` | 10,399 | 3,034 | **90 (`2.97%`)** | 888 | 2,056 | 0 | **0 (`0.00%`)** | `4.0` / `3.43 ± 0.90` | 7,365 (`110 = 1.49%`) |

  *(Conclusion: `median = 6.0`, `mean = 6.94 ± 4.99`, exact `dt==6` count `7,326 [40.7%]`, exact `dt==12` count `3,117 [17.3%]`, and `1–3 mo` count `4,479 [24.9%]` match the `21,055` cohort, whereas `392 [12.9%]`, `558 [18.4%]`, and `2,026 [11.2%]` in `make_numbers.py` are stale/unreproducible hardcoded literals.)*

---

## 1(b) Exact `12`-Pair Difference Between `18,021` and `18,009`
- **Theoretical slot difference:** Across `N = 21,055` filtered visits spanning `3,034` participants, the naive total number of consecutive pairs is `21,055 - 3,034 = 18,021` (and when ignoring `visit_month = NaN` after `sort_values`, row-pair differences would equal `18,021` if no `visit_month` were `NaN`).
- **Why actual intervals & transitions equal `18,009`:**
  In `server\ml\twin\data_build.py`:
  - Lines 70–88: `EXCLUDE_TIMEX = {"scmri", "nv", "AUT", "uns1"}` and `is_excluded_timex(visit)` returns `str(visit).strip() in EXCLUDE_TIMEX`.
  - Lines 543–547: **`12` consultations across `12` distinct participants** (`11 CN`, `1 MCI`) have **`visit = NaN`** (`str(NaN) == 'nan'`, which is NOT in `EXCLUDE_TIMEX`), so they received **`exclude_time_axis = 0`** while `parse_visit_month(NaN)` returned **`visit_month = NaN`**.
  - Consequently, inside `compute_dx_transitions` (`data_build.py` line 500: `df.dropna(subset=["DIAGNOSIS", "visit_month"])`) and any interval computation `.diff().dropna()`, those `12` rows are dropped (`21,055 - 12 = 21,043` rows with valid `visit_month` across `3,034` subjects -> `21,043 - 3,034 = 18,009` intervals and transitions, matching the sum `6848+354+45+299+6364+679+39+284+3097 = 18,009` in `09_data_audit.md` lines 88–90).
