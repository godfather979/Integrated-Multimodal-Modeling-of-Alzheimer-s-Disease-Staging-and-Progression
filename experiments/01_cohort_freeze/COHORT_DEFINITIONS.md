# Cohort Definitions & Evaluation Protocol (Quoted From Code)

**Source Code Audited (Read-Only):**
- `server/ml/twin/constants.py`
- `server/ml/twin/data_build.py`
- `server/ml/twin/stager.py`
- `server/experiments/exp09_baseline_stager.py`
- `server/experiments/exp10_progression.py`
- `server/ml/lstm_model/train_model.py`
- `server/experiments/eval_vitals_features.py`

---

## 1. Master Time-Axis Filtering & Split Definition

From `server/ml/twin/constants.py` (`VISIT_MONTH_RULES`, lines 55–63) and `data_build.py` (`EXCLUDE_TIMEX`, line 70):
- `"bl": 0`, `"sc": 0` — collapsed into month `0.0` (`bl` values preferred, `sc` fills gaps).
- Excluded administrative/unscheduled codes (`exclude_time_axis = 1`, `visit_month = NaN`): `"scmri"`, `"nv"`, `"AUT"`, `"uns1"`.
- Master filtered cohort for modeling (`exp09_baseline_stager.py:251-253`, `exp10_progression.py:455-456`):
  ```python
  df = df[df["exclude_time_axis"] == 0].copy()
  df = df.dropna(subset=["DIAGNOSIS"])
  ```
- Resulting row counts in `server/data/unified_visits.parquet`:
  - Total raw rows: `22,168` (`3,034` subjects)
  - Filtered time-axis with valid `DIAGNOSIS`: `21,055` (`3,034` subjects)

### Patient-Level Stratified Split (`server/ml/twin/data_build.py:440-481`)
```python
for sid in subjects:
    grp = df[df["subject_id"] == sid].sort_values("visit_month")
    bl_dx = grp["DIAGNOSIS"].iloc[0]
    ever_conv = int(grp["DIAGNOSIS"].nunique() > 1)
    sub_info.append({"subject_id": sid, "bl_dx": bl_dx, "ever_conv": ever_conv})
```
> **Crucial detail:** In `make_splits`, `ever_conv` is defined as `grp["DIAGNOSIS"].nunique() > 1` (any change in diagnostic label across follow-up, including MCI$\to$CN or AD$\to$MCI reversions), stratified `70% / 15% / 15%` via two `StratifiedShuffleSplit` calls (`random_state=42`):
> `train`: `2,123` subjects (`15,643` raw visits; `14,871` time-axis valid-DX visits)
> `val`: `455` subjects (`3,331` raw visits; `3,162` time-axis valid-DX visits)
> `test`: `456` subjects (`3,194` raw visits; `3,022` time-axis valid-DX visits)

*(Note: `table1_cohort_splits.tex` in the thesis had `15,488 / 3,486 / 3,194` raw visits summing to `22,168`, whereas applying `splits.json` directly to `unified_visits.parquet` yields `15,643 / 3,331 / 3,194 = 22,168` raw and `14,871 / 3,162 / 3,022 = 21,055` time-axis visits.)*

---

## 2. Backward-Only MRI & Vitals Joins + Forbidden Features

- **MRI Join (`data_build.py:380-411`, `constants.py:66`):**
  ```python
  merged = pd.merge_asof(
      valid_base, valid_adsp, by="subject_id",
      left_on="_cog_date", right_on="_scan_date",
      direction="backward", suffixes=("", "_adsp_dup")
  )
  within_tol = (gap_days.notna()) & (gap_days <= tolerance_days) # tolerance_days = 180
  ```
  Future MRI scans are never matched; scans older than `180` days have `mri_obs = 0` and all MRI features set to `NaN`.
- **Forbidden Features (`constants.py:17-38`):** `16` columns blacklisted: `num_visits`, `num_dirty_rows`, `num_dirty_mmse`, `num_dirty_cdglobal`, `num_dirty_totscore`, `CDGLOBAL_traj_type`, `MMSCORE_traj_type`, `TOTSCORE_traj_type`, `CDGLOBAL_is_missing`, `MMSCORE_is_missing`, `TOTSCORE_is_missing`, `imputation_confidence`, `DX`, `DX_bl`, `BCPREDX`, `num_visits_so_far`.

---

## 3. Model A Staging & Paired Modality Subsets (`exp09_baseline_stager.py`)

- **Evaluation Unit:** Single filtered time-axis visit (`N = 3,022` test visits across `456` subjects; CN=`1,195`, MCI=`1,237`, AD=`590`).
- **Tier Masking at Inference (`exp09_baseline_stager.py:164-171`):**
  ```python
  for col in tier_all:
      if col not in feat_cols:
          X[col] = np.nan
  return stager._calibrated_probs(X)
  ```
  All tiers are evaluated using the same 31-feature unified `CatBoostClassifier` (`stager_model.cbm`, `temperature = 0.8554399851928394`). Note: `exp09` evaluates `_calibrated_probs(X)` **without** the heuristic `apply_clinical_rules` overrides inside `TwinStager.predict_one`.
- **Paired Modality Subsets (`exp09_baseline_stager.py:288, 323`):**
  - CSF paired subset (`T2b` vs `T3`): `df_test["ABETA"].notna()`.
  - MRI paired subset (`T2b` vs `T2b_MRI` and `T2b` vs `T4`): `df_test["mri_obs"] == 1`.

---

## 4. Model B Longitudinal Anchors, Tolerance Window & Baselines (`exp10_progression.py`)

- **Anchor Visit Eligibility (`exp10_progression.py:175-184`):**
  Every visit `i` of a subject with at least one observed cognitive scale (`MMSE_obs + CDGLOBAL_obs + TOTSCORE_obs >= 1`) is eligible as an anchor visit. Repeated anchor visits per subject are included and accounted for by subject-cluster bootstrap.
- **Horizon Matching & Tolerance Window (`exp10_progression.py:186-191`):**
  For horizon `h` in `{6, 12, 24}` months, `target_month = anchor["visit_month"] + h`, and the matched future visit is the nearest future visit strictly after the anchor within `+/- 3` months:
  ```python
  future_candidates = grp[(grp["visit_month"] > anchor["visit_month"]) & (diffs <= 3)]
  future = future_candidates.loc[diffs[future_candidates.index].idxmin()]
  ```
- **Per-Target Regression Eligibility (`exp10_progression.py:495`):**
  For `target` in `{MMSE, CDGLOBAL, TOTSCORE}`, evaluation uses:
  ```python
  test_valid = anc_test[feat_cols + [y_col, anc_col, slope_col, "subject_id"]].dropna(subset=[y_col, anc_col])
  ```
  where `y_col = future_{target}` and `anc_col = anchor_{target}`.
- **Persistence & Slope Extrapolation Baselines (`exp10_progression.py:199-223, 514-515`):**
  - **Persistence:** `y_hat_{t+h} = anchor_{target}` (carry-forward current anchor score).
  - **Linear Slope Extrapolation:** Uses the most recent prior visit with non-null `target` (`dt = anchor_month - last_prior_month > 0`): `s = (curr_val - last_prior_val) / dt`, `proj = clip(curr_val + s * h, bounds)`. Falls back to `curr_val` (persistence) when no prior valid visit exists.
- **Subgroup & Consultation-History "Overall" Definition (`E00_freeze` standardized):**
  Every stratum in `stage-subgroup` (`CN`, `MCI`, `AD` at anchor `anchor_dx`) and `consultation-history` (`1`, `2`, `>=3` cumulative time-axis consultations up to and including the anchor visit) partitions the **exact same `test_valid` anchor cohort** evaluated in the primary horizon table (`MMSE@6m`, `12m`, `24m`), so `sum(N_strata) == N_overall` and the sample-weighted MAE equals `Overall` MAE identically.

---

## 5. Non-Demented Conversion Risk Definition (`exp10_progression.py:193-196, 538`)

- **Conversion Target (`exp10_progression.py:193-196`):**
  ```python
  converted = int(future_dx > anchor_dx) # strict ordinal increase (CN->MCI, CN->AD, or MCI->AD)
  reversion = int(future_dx < anchor_dx)
  ```
  *(Note: `converted` here means **any diagnostic progression** `future_dx > anchor_dx`, including `CN -> MCI`, `CN -> AD`, and `MCI -> AD`, among non-demented anchors `anchor_dx < 3` where `1=CN, 2=MCI, 3=AD`.)*
- **Evaluated Population (`exp10_progression.py:538`):**
  ```python
  test_notad = anc_test[anc_test["anchor_dx"] < 3].dropna(subset=["anchor_dx", "anchor_MMSE", "converted"])
  ```
  *(For reconciliation, E00 also evaluates all `anchor_dx < 3` anchors without dropping missing `anchor_MMSE`.)*

---

## 6. Sequence Windows (`server/ml/lstm_model/train_model.py:122-135` vs `splits.json`)

- `train_model.py` built sliding windows of length `T <= 3` over `FEATURE_COLS = ['entry_age', 'CDGLOBAL', 'MMSCORE', 'TOTSCORE', 'visit_month']` for subjects with `>= 3` filtered visits (`for i in range(2, n): seq = group.iloc[max(0, i-3):i] -> target = group.iloc[i]['DIAGNOSIS']`).
- **Critical Leakage Fix in E00:** `train_model.py` originally used an unstratified `80/20` random split (`train_test_split(..., test_size=0.2, random_state=42)`), overlapping `splits.json["test"]`. E00 evaluates sequence models strictly on `splits.json` (`train`/`val` for fitting & early stopping; `test` for reporting) under both next-visit history (`[t-3..t-1] -> DX_t`) and same-visit-included 3-visit window (`[t-2..t] -> DX_t`) on identical test windows.
