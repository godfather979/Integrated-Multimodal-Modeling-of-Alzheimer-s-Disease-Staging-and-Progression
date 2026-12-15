# E00 Frozen Evaluation Check Report (`CHECK.md`)

## 1. What Was Run
- **Script:** `experiments/E00_freeze/run.py` (plus `_common/init_common.py` for split manifest, SHA-256 registry, and paper claims inventory), executed under `D:\family\MiniProject\Allele Prediction\venv\Scripts\python.exe` (`catboost==1.2.10`, `torch==2.6.0+cpu`, `scikit-learn==1.8.0`, `pandas==3.0.3`, `scipy==1.17.1`).
- **Frozen Configuration (`_common/config.yaml`):** `seed = 42`, `B = 1,000` patient-cluster bootstraps, `P = 10,000` paired cluster-swap / sign-flip permutation tests.
- **Assertions Enforced in Code:**
  - `len(train_sids & val_sids) == 0`, `len(train_sids & test_sids) == 0`, `len(val_sids & test_sids) == 0` -> **PASSED (`0` subject overlap)**.
  - `FORBIDDEN_FEATURES` check on all Model A, Model B, Conversion, Ablation, and Sequence feature lists -> **PASSED (`0` forbidden features)**.
  - Test split (`456` subjects, `3,194` raw / `3,022` filtered time-axis consultations) used strictly for final reporting; validation split (`455` subjects, `3,162` time-axis consultations) used solely for temperature scaling, residual quantiles, and neural early stopping.
- **Private Files Written Strictly to `_private/` (NOT for Overleaf/publication):**
  - `_private/split_manifest.csv` (`sha256: e83576e288b0785e658462ac85f4378ef35891799e8ab213e3b61edd4fc0ff2c`)
  - `_private/model_a_test_predictions.csv`
  - `_private/model_b_mmse_test_predictions.csv`
  - `_private/conversion_test_predictions.csv`

---

## 2. Exact Cohort Definitions Confirmed from Code
- **Master Dataset:** `server/data/unified_visits.parquet` (`22,168` raw rows across `3,034` subjects); filtering `exclude_time_axis == 0` and non-null `DIAGNOSIS` gives `21,055` consultations (`14,871` Train / `3,162` Val / `3,022` Test).
- **Model A (`stager_model.cbm`, `T=0.8554`):** Evaluates all `3,022` test visits (`456` subjects; CN=`1,195`, MCI=`1,237`, AD=`590`) without rules (`_calibrated_probs`), masking out-of-tier inputs to `NaN`.
- **Model B & Conversion (`progression_gbm_*.cbm`):** Anchors require `>= 1` observed cognitive score (`MMSE`, `CDGLOBAL`, or `TOTSCORE`); future visit matched strictly after anchor within `+/- 3` months; regression filtered per target on non-null `(anchor_{target}, future_{target})`; conversion restricted to `anchor_dx < 3` with `converted = (future_dx > anchor_dx)`. Subgroup & consultation-history tables partition the exact `MMSE` regression anchor sets so `Overall` matches identically.
- **Sequences:** Length `T <= 3` sliding windows (`entry_age, CDGLOBAL, MMSE, TOTSCORE, visit_month`) over `splits.json` (`2,130` test windows across `350` subjects), evaluated for both strictly prior history (`next_visit`, `train_model.py` formulation) and current-visit-included history (`current_visit`).

---

## 3. Key Verified Numbers (Held-Out Test Split)
- **Model A (`stager_model.cbm`, `N=3,022`, `456` subj):**
  - `T1`: Acc `0.3954`, BalAcc `0.3333`, Macro-F1 `0.1889 [0.1721, 0.2053]`, Rec `(1.000, 0.000, 0.000)`, ECE `0.0999` *(tier-specific `stager_T1.cbm`: Acc `0.4120`, F1 `0.3765`)*.
  - `T1b`: Acc `0.3954`, BalAcc `0.3333`, Macro-F1 `0.1889 [0.1721, 0.2053]`, Rec `(1.000, 0.000, 0.000)`, ECE `0.2851` *(tier-specific `stager_T1b.cbm`: Acc `0.5678`, F1 `0.5692`)*.
  - `T2a`: Acc `0.7707`, BalAcc `0.7335`, Macro-F1 `0.7496 [0.7274, 0.7720]`, Rec `(0.9473, 0.7074, 0.5458)`, ECE `0.0280`.
  - `T2b`: Acc `0.7740`, BalAcc `0.7421`, Macro-F1 `0.7563 [0.7348, 0.7780]`, Rec `(0.9473, 0.6993, 0.5797)`, ECE `0.0206`.
  - `T3`: Acc `0.7720`, BalAcc `0.7524`, Macro-F1 `0.7549 [0.7324, 0.7788]`, Rec `(0.9071, 0.6993, 0.6508)`, ECE `0.0191`.
  - `T4`: Acc `0.7836`, BalAcc `0.7708`, Macro-F1 `0.7725 [0.7526, 0.7930]`, Rec `(0.8377, 0.7680, 0.7068)`, ECE `0.0192`.
- **Model B Regression (`MMSE` / `CDGLOBAL` / `TOTSCORE` vs. Persistence & Slope):**
  - `MMSE`: 6m `1.3847` (`N=755`, `p_perm=0.274` vs Pers `1.4252`), 12m `1.4652 [1.3535, 1.5806]` (`N=1,135`, `p_perm=0.0016` vs Pers `1.6026`, Slope `2.1077`), 24m `1.5603` (`N=880`, `p_perm=0.0033` vs Pers `1.7386`).
  - `CDGLOBAL`: 6m `0.0642` (`N=748`, loses to Pers `0.0608`, `p_perm=0.206`), 12m `0.1133` (`N=1,140`, loses to Pers `0.1118`, `p_perm=0.675`), 24m `0.1385` (`N=887`, beats Pers `0.1522`, `p_perm=0.028`).
  - `TOTSCORE` (ADAS11): 6m `2.8408` (`N=527`, `p_perm=0.223`), 12m `2.9025` (`N=872`, `p_perm=0.0001`), 24m `3.1195` (`N=664`, `p_perm=0.0001`).
  - **12m MMSE Stage & History (`N=1,135`, Overall `1.4652`):** CN `0.9535` (`N=293`), MCI `1.4342` (`N=605`), AD `2.1771` (`N=237`); History: 1 visit `1.4048` (`N=253`), 2 visits `1.6317` (`N=253`), $\ge 3$ visits `1.4226` (`N=629`).
- **Conversion Risk (`exp10` matched non-AD & MMSE non-null):**
  - 6m (`N=864`, `46` events): AUROC `0.6239 [0.5357, 0.7087]`, PR-AUC `0.1158`, BSS `+0.0089`, ECE `0.0111` (Stage+MMSE baseline `0.6536`).
  - 12m (`N=1,239`, `109` events): AUROC `0.7615 [0.7031, 0.8188]`, PR-AUC `0.3576`, BSS `+0.1379`, ECE `0.0198` (baseline `0.7013`); rank quintiles `2.42% -> 24.60%`.
  - 24m (`N=937`, `143` events): AUROC `0.8111 [0.7564, 0.8611]`, PR-AUC `0.5112`, BSS `+0.2088`, ECE `0.0221` (baseline `0.7291`); rank quintiles `1.60% -> 42.55%`.
- **Paired Modality Ablations:**
  - Staging CSF (`T3 vs T2b`, `N=486`, `178` subj): $\Delta\text{F1}=+0.0135$ `[-0.0009, 0.0320]`, $p_{\text{perm}}=0.1078$ (Null).
  - Staging Isolated MRI (`T2b+MRI vs T2b`, `N=1,996`, `344` subj): $\Delta\text{F1}=+0.0201$ `[0.0014, 0.0396]`, $p_{\text{perm}}=0.0515$.
  - Staging Multimodal (`T4 vs T2b`, `N=1,996`, `344` subj): $\Delta\text{F1}=+0.0267$ `[0.0080, 0.0460]`, $p_{\text{perm}}=0.0126$.
  - 12m MMSE Forecast `+MRI` (`N=1,135` all): $\Delta\text{MAE}=-0.0103$ `[-0.0401, 0.0216]`, $p_{\text{perm}}=0.5438$ (Null); (`N=978` MRI-obs): $\Delta\text{MAE}=-0.0136$, $p_{\text{perm}}=0.4266$ (Null).
  - 12m MMSE Forecast `+Vitals` (`N=1,135` all): $\Delta\text{MAE}=+0.0037$ `[-0.0171, 0.0246]`, $p_{\text{perm}}=0.7141$ (Null).
- **Sequence Comparison (`N=2,130` test windows, `350` subj):**
  - `current_visit`: BiLSTM ZeroFill `84.69%`, Sentinel `-999` `84.41%`, BinaryMask `86.24%` (F1 `85.39%`, loss `0.3701`), Masked GRU `85.26%`, CatBoost Native NaN **`86.53%`** (F1 `85.81%`, loss `0.3591`; vs. BinaryMask BiLSTM $p_{\text{perm}}=0.6650$).
  - `next_visit`: BiLSTM ZeroFill `84.37%`, Sentinel `-999` `83.19%`, BinaryMask `84.32%`, Masked GRU `84.13%`, CatBoost `83.90%` — all lower than `Persistence_prev_DX` **`90.61%`** ($p_{\text{perm}}=0.0001$).

---

## 4. Surprising Findings & Issues Discovered
1. **Stale `stager_meta.json` & T1/T1b Collapse:** `stager_meta.json` top-level fields (`0.541/0.449 .. 0.811/0.796`) contradict the `per_class` blocks embedded inside the *same* JSON file (`0.3954/0.1889 .. 0.7836/0.7725`), which match the actual saved `stager_model.cbm`. At `T1` and `T1b`, unified `stager_model.cbm` predicts CN for `100%` of visits; only tier-specific training (`stager_T1.cbm`/`stager_T1b.cbm`) recovers multi-class recall (`0.3765`/`0.5692` F1).
2. **Legacy `1.58`, `0.892`, `N=754`, `N=846`, and `+-1.2/+-1.8/+-2.4` Cannot Be Reproduced:** All five originated in hardcoded `make_numbers.py` / exploratory runs and fail verification on `splits.json["test"]`. Heuristic MMSE intervals `+-1.2/+-1.8/+-2.4` only cover `59.47% / 70.93% / 78.75%`, whereas validation-fitted asymmetric 90% quantiles achieve `90.86% / 90.48% / 89.89%`.
3. **Consultation History Effect Is Non-Monotonic (`1.4048 -> 1.6317 -> 1.4226`):** Recomputing on `N=1,135` true test anchors refutes the thesis claim that more prior consultations monotonically reduce Model B MAE (`1.58 -> 1.44 -> 1.36`).
4. **Two Bugs Found in Legacy Code:** (a) `server/experiments/eval_vitals_features.py` mapped vitals via `.set_index("subject_id").to_dict()` (keeping only a patient's last vitals for every anchor); E00 fixed this with `merge_asof(..., direction="backward")` on `exam_date` (`99.3%` coverage on 12m anchors, null $\Delta\text{MAE} = +0.0037, p=0.714$). (b) `server/ml/lstm_model/train_model.py` used a leaky random 80/20 split; E00 retrained cleanly on `splits.json`. Also TensorFlow failed to import inside standard Windows sandbox (`PermissionError` reading `~/.keras/keras.json`), so E00 ran clean PyTorch BiLSTM/GRU implementations (`seed=42`).

---

## 5. What You Must Verify & Approve Before Updating `paper/`
1. **Model A choice:** Confirm updating `Table 5` and text from stale `stager_meta` (`0.811/0.796`) to exact frozen `stager_model.cbm` (`0.7836/0.7725`, plus `stager_T1/T1b` note) — OR switching to `stager_model_v2.cbm` (`T4: 0.7935/0.7832`).
2. **Model B weights choice:** Confirm keeping `exp10` weights (`progression_gbm_*`, 12m MMSE `1.4652`) vs. later `v2` delta weights (`progression_gbm_delta_*`, 12m MMSE `1.5014`).
3. **Approve updated LaTeX table snippets** drafted in `experiments/E00_freeze/latex/Table01_update.tex`..`Table10_update.tex` before replacing files in `paper/`.
4. **Proceed to `E01`+ follow-up tasks:** Network centrality / stationary distribution / absorbing hitting times (`Table 11` Panel A) and 31-feature Louvain modularity (`Table 11` Panel B) remain uncomputed (`Section 5.10`/`5.11`).
