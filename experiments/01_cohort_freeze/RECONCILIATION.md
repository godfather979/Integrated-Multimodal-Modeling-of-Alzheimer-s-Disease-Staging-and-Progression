# E00 Frozen Single-Run Reconciliation Report (`RECONCILIATION.md`)

This document reconciles every numeric discrepancy flagged in `paper/main.tex`, `paper/tables/`, and `notes/CONSISTENCY_CHECK.md` against the single frozen re-evaluation run (`experiments/E00_freeze/run.py`, `seed=42`, `B=1000` patient-cluster bootstraps, `P=10000` paired cluster permutations) on the subject-level split (`splits.json`: `2,123` Train / `455` Val / `456` Test subjects; `0` overlap).

---

## 1. Required Discrepancy Reconciliations

### 1.1 24-Month (and 12-Month) Conversion AUROC: `0.8111` vs. `0.862` vs. `0.892`
| Item | 12-Month AUROC | 24-Month AUROC | Sample / Source |
|---|---:|---:|---|
| **Thesis Abstract (`final_metrics.json`)** | `0.885 [0.85, 0.92]` | `0.862 [0.82, 0.90]` | Early pre-freeze JSON snapshot (`final_metrics.json:48-50`; paired with 6m `0.871`) |
| **Thesis Prose (`partB_thesis/main.tex:694`, `table_conversion_quintiles.tex`)** | `0.864 [0.835, 0.892]` (PR-AUC `0.68`) | `0.892 [0.868, 0.915]` (PR-AUC `0.76`) | Unreconciled quintile cohort ($N=1,716$ at 12m, $1,666$ at 24m) in `make_numbers.py` |
| **Paper Draft (`main.tex` + `Table08.tex`)** | `0.7615 [0.703, 0.819]` (Panel A); flagged `0.864` / `0.885` | `0.8111 [0.756, 0.861]` (Panel A); flagged `0.862` / `0.892` | Mixed `exp10` Panel A vs. legacy Panel B quintiles (`N=1,716`/`1,666`) |
| **E00 Frozen Run (`progression_gbm_conv_*.cbm`)** | **`0.7615 [0.7031, 0.8188]`** ($N=1,239$, `109` events, `277` subj; PR-AUC `0.3576`, BSS `+0.1379`, ECE `0.0198`) | **`0.8111 [0.7564, 0.8611]`** ($N=937$, `143` events, `217` subj; PR-AUC `0.5112`, BSS `+0.2088`, ECE `0.0221`) | Exact `exp10` matched non-AD & non-null MMSE cohort *(Note: all non-AD anchors without MMSE filter gives `0.7622` [$N=1,257$, `110` events] and `0.8129` [$N=949$, `144` events])* |

- **Root Cause:** `0.862` (`final_metrics.json`) and `0.864 / 0.892` (`partB_thesis` prose & `make_numbers.py` quintiles with `N=1,716/1,666`) originated from earlier unstratified or exploratory cohorts (note `1,716` > total non-AD test anchors `1,257`/`949`!). Re-evaluating the actual frozen weights `progression_gbm_conv_{6,12,24}m.cbm` on `splits.json["test"]` reproduces `exp10_progression_results.md` identically (`0.6239` at 6m, `0.7615` at 12m, `0.8111` at 24m).
- **Single Number to Report:**
  - **6m:** AUROC **`0.6239`** `[0.5357, 0.7087]` ($N=864$, `46` events, `195` subj; Stage+MMSE baseline `0.6536`; PR-AUC `0.1158`, BSS `+0.0089`, ECE `0.0111`).
  - **12m:** AUROC **`0.7615`** `[0.7031, 0.8188]` ($N=1,239$, `109` events, `277` subj; baseline `0.7013`; PR-AUC `0.3576`, BSS `+0.1379`, ECE `0.0198`).
  - **24m:** AUROC **`0.8111`** `[0.7564, 0.8611]` ($N=937$, `143` events, `217` subj; baseline `0.7291`; PR-AUC `0.5112`, BSS `+0.2088`, ECE `0.0221`).
  - Replace `Table08` Panel B legacy quintiles (`N=1,716/1,666`) with the frozen E00 quintiles on the exact same cohort (`Q1 -> Q5` empirical rank quintiles: `2.42% -> 24.60%` at 12m [$N=1,239$]; `1.60% -> 42.55%` at 24m [$N=937$]; fixed cutoffs `<=0.08` to `>0.58`: `3.90% -> 100.00%` at 12m, `5.75% -> 62.50%` at 24m).

---

### 1.2 12-Month MMSE MAE (`1.465` vs. `1.58`) & Subgroup/History `Overall` Consistency
| Item | 6-Month MMSE MAE | 12-Month MMSE MAE | 24-Month MMSE MAE | Sample / Source |
|---|---:|---:|---:|---|
| **Thesis `table5_forecast_mae.tex` (`exp10`)** | `1.385` ($N=755$) | `1.465` ($N=1,135$) | `1.560` ($N=880$) | Saved `progression_gbm_MMSE_*.cbm` (`exp10`) |
| **Thesis `table_forecast_by_stage.tex` (`Overall`) & `table_forecast_by_nvisits.tex` (`1 visit`)** | `1.14 [1.06, 1.22]` | `1.58 [1.47, 1.70]` | `2.31 [2.16, 2.47]` | Hardcoded in `make_numbers.py` (`N=1,716` / `N=846`) |
| **Paper Draft (`main.tex`, `Table06.tex`, `Table07.tex`)** | `1.385` in Table 6; `1.14` in Table 7 | `1.465` in Table 6; `1.58` in Table 7 | `1.560` in Table 6; `2.31` in Table 7 | Both values kept with `Flag (ii)` `\todo` |
| **E00 Frozen Run (`progression_gbm_MMSE_*.cbm`)** | **`1.3847`** `[1.2613, 1.5128]` ($N=755$, `225` subj) | **`1.4652`** `[1.3535, 1.5806]` ($N=1,135$, `266` subj) | **`1.5603`** `[1.4028, 1.7252]` ($N=880$, `223` subj) | Exact `exp10` test anchors; `Overall` in stage & history tables matches identically |

- **Root Cause:** `1.14 / 1.58 / 2.31` (`make_numbers.py`) was an editorial placeholder/simulated benchmark (`N=1,716` / `846`, where `846` was mistakenly pasted from sequence windows and the stage-weighted 12m mean of `table_forecast_by_stage` itself was `1.471 != 1.58`).
- **Single Number to Report:**
  - **Overall MMSE MAE:** **`1.385`** (`6m`, $N=755$), **`1.465`** (`12m`, $N=1,135$), **`1.560`** (`24m`, $N=880$).
  - **Verified Stage Subgroups (12m, $N=1,135$ total):** CN `0.9535` ($N=293$, `82` subj), MCI `1.4342` ($N=605$, `159` subj), AD `2.1771` ($N=237$, `96` subj) -> Overall **`1.4652`** ($N=1,135$).
  - **Verified Consultation History (12m, $N=1,135$ total):** 1 visit `1.4048` ($N=253$), 2 visits `1.6317` ($N=253$), $\ge 3$ visits `1.4226` ($N=629$) -> Overall **`1.4652`** ($N=1,135$). *(Notably, prior consultation depth does NOT monotonically lower MAE under frozen Model B, confirming Model B uses only current-anchor features!)*
  - *(Note also: `progression_gbm_delta_MMSE_*m.cbm` weights saved from later `v2` work give `1.3882` / `1.5014` / `1.6315` vs. `exp10`'s `1.3847` / `1.4652` / `1.5603`.)*

---

### 1.3 Model A Tier Metrics & T2b/T4 Per-Class Recalls
| Tier | Paper Draft (`exp09` / `stager_meta` top-level) | Thesis `main.tex:574` / `table_tier_class_metrics` | E00 Frozen Run (`stager_model.cbm`, `T=0.8554`, $N=3,022$) | E00 Tier-Specific (`stager_T1/T1b.cbm`) |
|---|---|---|---|---|
| **T1** | Acc `0.541`, F1 `0.449`, Rec `(1.000/0.000/0.000)` | — | **Acc `0.3954`, BalAcc `0.3333`, F1 `0.1889 [0.1721, 0.2053]`**, Rec `(1.000, 0.000, 0.000)` | Acc `0.4120`, F1 `0.3765 [0.3325, 0.4203]` |
| **T1b** | Acc `0.687`, F1 `0.656`, Rec `(1.000/0.000/0.000)` | Rec `(1.000/0.000/0.000)` | **Acc `0.3954`, BalAcc `0.3333`, F1 `0.1889 [0.1721, 0.2053]`**, Rec `(1.000, 0.000, 0.000)` | Acc `0.5678`, F1 `0.5692 [0.5354, 0.6039]` |
| **T2a** | Acc `0.790`, F1 `0.771` | — | **Acc `0.7707`, BalAcc `0.7335`, F1 `0.7496 [0.7274, 0.7720]`**, Rec `(0.947, 0.707, 0.546)` | — |
| **T2b** | Acc `0.804`, F1 `0.788`, Rec `(0.947/0.699/0.580)` | Rec `0.884 / 0.697 / 0.781` | **Acc `0.7740`, BalAcc `0.7421`, F1 `0.7563 [0.7348, 0.7780]`**, Rec `(0.947, 0.699, 0.580)` | — |
| **T3** | Acc `0.802`, F1 `0.785` | — | **Acc `0.7720`, BalAcc `0.7524`, F1 `0.7549 [0.7324, 0.7788]`**, Rec `(0.907, 0.699, 0.651)` | — |
| **T4** | Acc `0.811`, F1 `0.796`, Rec `(0.838/0.768/0.707)` | Rec `0.879 / 0.702 / 0.814` | **Acc `0.7836`, BalAcc `0.7708`, F1 `0.7725 [0.7526, 0.7930]`**, Rec `(0.838, 0.768, 0.707)` | — |

- **Root Cause:** `stager_meta.json` itself is internally corrupted/stale: its `per_class` dictionary (lines 185–442) stores the exact `stager_model.cbm` confusion reports (`T1/T1b = 0.3954/0.1889`, `T2b = 0.7740/0.7563`, `T4 = 0.7836/0.7725`), while its top-level `accuracy`/`macro_f1` fields retain higher numbers (`0.541/0.449` .. `0.811/0.796`) from an earlier run. Furthermore, `0.884/0.697/0.781` and `0.879/0.702/0.814` in thesis prose matched neither `stager_model.cbm` nor `model_A_v2` (`0.875/0.715/0.793`). On unified `stager_model.cbm`, missing `CDGLOBAL=NaN` defaults push `T1`/`T1b` onto 100% CN prediction (mathematical impossibility of F1 `0.449`/`0.656` with `1.000/0.000/0.000` recall!).
- **Single Number to Report:** Report exact E00 `stager_model.cbm` numbers (**T1/T1b `0.3954 / 0.1889`** unified collapse + tier-specific reference `0.3765` / `0.5692`, **T2a `0.7707 / 0.7496`**, **T2b `0.7740 / 0.7563` [recalls `0.947/0.699/0.580`]**, **T3 `0.7720 / 0.7549`**, **T4 `0.7836 / 0.7725` [recalls `0.838/0.768/0.707`]**). *(Or explicitly upgrade to `stager_model_v2.cbm` T4 `0.7935 / 0.7832` in a separate decision — do not mix the two.)*

---

### 1.4 Paired Ablation Subsets (`N=486/1,996` vs. `N=754`)
- **Thesis Prose / `table7_paired_ablations`:** Claimed `N=754` complete test visits (`T2b->T3` $\Delta\text{F1}=-0.002, p=0.68$; `T2b->T4` $\Delta\text{F1}=+0.011, p=0.018$).
- **Paper Draft (`Table10.tex`):** Reported `exp09` `N=486` (`+0.0135`) and `N=1,996` (`+0.0201` / `+0.0267`) while flagging `N=754`.
- **E00 Frozen Run (`df_test`, $N=3,022$):**
  - Exact CSF-observed (`ABETA` non-null): **$N=486$ visits (`178` subjects)** -> $\Delta\text{F1} = \mathbf{+0.0135}$ `[-0.0009, 0.0320]`, $p_{\text{perm}} = 0.1078$ (Null).
  - Exact MRI-observed (`mri_obs==1`): **$N=1,996$ visits (`344` subjects)** -> Isolated MRI (`T2b_MRI vs T2b`) $\Delta\text{F1} = \mathbf{+0.0201}$ `[0.0014, 0.0396]`, $p_{\text{perm}} = 0.0515$; Combined `T4 vs T2b` $\Delta\text{F1} = \mathbf{+0.0267}$ `[0.0080, 0.0460]`, $p_{\text{perm}} = 0.0126$.
  - Exact Simultaneous Complete CSF + MRI (`ABETA.notna() & mri_obs==1`): **$N=472$ visits (`177` subjects)** -> $\Delta\text{F1} = \mathbf{+0.0220}$ `[0.0000, 0.0453]`, $p_{\text{perm}} = 0.0678$.
  - **12m MMSE Forecast +MRI vs Base:** **$N=1,135$ all anchors (`266` subj)**: $\Delta\text{MAE} = \mathbf{-0.0103}$ `[-0.0401, 0.0216]`, $p_{\text{perm}} = 0.5438$; **$N=978$ `mri_obs==1` anchors (`246` subj)**: $\Delta\text{MAE} = \mathbf{-0.0136}$ `[-0.0477, 0.0204]`, $p_{\text{perm}} = 0.4266$ (both Null).
  - **12m MMSE Forecast +Vitals vs Base (proper backward `exam_date` join):** **$N=1,135$ (`266` subj)**: $\Delta\text{MAE} = \mathbf{+0.0037}$ `[-0.0171, 0.0246]`, $p_{\text{perm}} = 0.7141$; **$N=1,127$ `vitals_obs==1` (`263` subj)**: $\Delta\text{MAE} = \mathbf{-0.0002}$ `[-0.0195, 0.0207]`, $p_{\text{perm}} = 0.9857$ (Null).
- **Root Cause:** `N=754` does not exist in `df_test` (`N=486` CSF, `N=1,996` MRI, `N=472` overlap). Also note that `exp10_progression_results.md` reported `N=1,143` (`267` subj, `1.474 -> 1.462`, `delta=-0.0122`) for the 12m MRI forecast ablation because `exp10` did not drop `anchor_MMSE.isna()` on that contrast (`dropna(subset=["future_MMSE"])` only!).
- **Single Numbers to Report:** **`N=486` (`178` subj) for CSF**, **`N=1,996` (`344` subj) for MRI staging**, and **`N=1,135` (`266` subj) / `N=978` (`246` subj, `mri_obs==1`)** for 12m MMSE +MRI forecasting, alongside `p_perm` values from E00.

---

### 1.5 ADAS11 (`TOTSCORE`) MAE Variants (`2.841/2.903/3.120` vs `2.989/3.095/3.292` vs `1.82/2.45/3.12`)
- **Thesis Prose (`partB_thesis/main.tex:607`):** `1.82` (6m), `2.45` (12m), `3.12` (24m).
- **Earlier Snapshot (`final_metrics.json:43-45`):** `2.989` (6m), `3.095` (12m), `3.292` (24m).
- **Paper Draft (`Table06.tex`):** `2.841` (6m, $N=527$), `2.903` (12m, $N=872$), `3.120` (24m, $N=664$), with footnote citing the other variants.
- **E00 Frozen Run (`progression_gbm_TOTSCORE_*.cbm`):** **`2.8408`** `[2.6089, 3.0748]` ($N=527$, `225` subj), **`2.9025`** `[2.6908, 3.1494]` ($N=872$, `265` subj), **`3.1195`** `[2.8243, 3.4406]` ($N=664$, `220` subj).
- **Root Cause:** `1.82/2.45` in thesis prose were unverified narrative figures; `2.989/3.095/3.292` came from an older `T2a`-feature run prior to adding `FAQTOTAL`/`MOCA` (`exp10_progression_results.md:35`).
- **Single Numbers to Report:** **`2.841` (`6m`), `2.903` (`12m`), `3.120` (`24m`)**.

---

## 2. Additional Findings & Reconciliations
1. **Prediction Interval Coverage & Scale (`Table07.tex`):** E00 confirms the paper's constant MMSE bounds (`+-1.2`, `+-1.8`, `+-2.4`) only cover **`59.47%` (6m), `70.93%` (12m), and `78.75%` (24m)** of held-out test anchors. Validation-fitted asymmetric 90% empirical quantiles cover **`90.86%` (`[-4.16, +2.63]`), `90.48%` (`[-4.29, +2.81]`), and `89.89%` (`[-4.42, +2.99]`)** cleanly, and symmetric 90% validation half-widths (`+-3.31`, `+-3.54`, `+-3.81`) cover `90.99%`, `91.37%`, and `90.45%`. Also `Table07` should report `CDGLOBAL` (the actual Model B target) rather than `CDRSB`.
2. **Partition Raw Visit Counts (`Table01.tex`):** Applying `splits.json` directly to `unified_visits.parquet` yields Train **`15,643` raw / `14,871` time-axis (`2,123` subj)**, Val **`3,331` raw / `3,162` time-axis (`455` subj)**, Test **`3,194` raw / `3,022` time-axis (`456` subj)** (Total `22,168` raw / `21,055` time-axis). Thesis `Table 1` had `15,488 / 3,486 / 3,194` raw visits (`155` visits shifted between Train and Val).
3. **Sequence Comparison (`Table09.tex`):** Legacy `lstm_model.keras` used a leaky random 80/20 split, and `846` windows in `make_numbers.py` could not be reproduced from any script (`846` appears only as a hardcoded constant). Under strict `splits.json` (`N=2,130` windows across `350` held-out test subjects), CatBoost native `NaN` leads when current-visit features are included (`86.53%` acc, `85.81%` F1, `0.3591` loss vs. Binary-Masked BiLSTM `86.24%`), whereas for leakage-free next-visit prediction (`[t-3..t-1] -> DX_t`), neural and CatBoost models perform statistically comparably (~`83.9%–84.4%`, all $p_{\text{perm}} \ge 0.46$), and all trail naive persistence (`90.61%` acc).
