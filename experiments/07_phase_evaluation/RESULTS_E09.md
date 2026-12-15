# Enrollment-Cohort Confirmation Results (`E09_phase`)

- **Locked Protocol:** `experiments/E09_phase/PRESPEC.md` (`SHA-256 = 7d29fd87ddbd5d6853b36dc43eafa6f5fcdea453cc315f51414db27cee5e3e9d`)
- **Repaired Data:** `experiments/E00f_final/data/unified_visits_final.parquet` (`SHA-256 = c6cb94dd58e7f30714ca320e49968ff0e20afdba52d6dcaf7e939b7894b1ed42`)
- **Private Phase Split Manifest:** `experiments/_private/e09_phase_split_manifest.csv` (`SHA-256 = 42aeab41e7d30da3c890cf46e9eef8b63a3c69f95f94c7b5a628840637b5ed63`)
- **Design Note:** Development (`ADNI1` + `ADNIGO`) vs. Confirmation (`ADNI2` + `ADNI3`) is an **enrollment-cohort holdout**, not a pure calendar/temporal holdout, because rollover participants initially enrolled in ADNI1/GO contribute their later follow-up visits to Development. Zero participant overlap asserted. Sequence models are excluded per `PRESPEC.md`.

## 1. Phase Split & Event Counts
| Cohort Slice | Subjects | Consultations | CN / MCI / AD (%) | CSF (%) | MRI (%) | APOE (%) | Primary (iii) 12m N (ev) | Primary (iii) 24m N (ev) |
|---|---:|---:|---|---:|---:|---:|---|---|
| Development (ADNI1+GO) | 913 | 9,431 | 30.4% / 42.8% / 26.8% | 18.1% | 72.0% | 100.0% | 2,513 (349) | 2,051 (457) |
|   - dev_train (85%) | 776 | 8,040 | 30.3% / 43.1% / 26.6% | 18.3% | 71.7% | 100.0% | 2,160 (295) | 1,767 (383) |
|   - dev_val (15%) | 137 | 1,391 | 30.8% / 41.1% / 28.0% | 17.5% | 74.3% | 100.0% | 353 (54) | 284 (74) |
| Confirmation (ADNI2+3) | 1,440 | 10,178 | 47.3% / 37.2% / 15.5% | 16.4% | 67.9% | 99.5% | 2,152 (198) | 1,529 (258) |
|   - ADNI2 | 759 | 6,782 | 40.5% / 41.4% / 18.0% | 24.6% | 73.2% | 99.8% | 1,640 (166) | 1,209 (213) |
|   - ADNI3 | 681 | 3,396 | 60.8% / 28.7% / 10.5% | 0.0% | 57.2% | 98.7% | 512 (32) | 320 (45) |
| Excluded Missing ORIGPROT | 681 | 1,446 | 51.8% / 37.3% / 10.9% | 0.0% | 1.7% | 80.6% | 115 (8) | 15 (0) |

## 2. Confirmation Staging (`T1`–`T4`, `ADNI2`+`ADNI3` Single-Shot Test)
| Tier | Feats | Dev-Val $T$ | N Visits (Subj.) | Acc | BalAcc | Macro-F1 [95% CI] | Recalls (CN/MCI/AD) | ECE |
|---|---:|---:|---|---:|---:|---|---|---:|
| T1 | 4 | 1.3247 | 10,178 (1440) | 0.3711 | 0.4389 | 0.3492 [0.3263, 0.3733] | 0.115/0.602/0.601 | 0.1108 |
| T1b | 5 | 0.9445 | 10,178 (1440) | 0.4594 | 0.5556 | 0.4624 [0.4431, 0.4834] | 0.194/0.641/0.831 | 0.1706 |
| T2a | 7 | 0.9791 | 10,178 (1440) | 0.7437 | 0.7647 | 0.7327 [0.7186, 0.7447] | 0.693/0.773/0.829 | 0.0503 |
| T2b | 10 | 1.0779 | 10,178 (1440) | 0.7261 | 0.7490 | 0.7189 [0.7045, 0.7324] | 0.655/0.781/0.811 | 0.0317 |
| T3 | 15 | 0.9281 | 10,178 (1440) | 0.7262 | 0.7525 | 0.7174 [0.7032, 0.7306] | 0.658/0.770/0.830 | 0.0387 |
| T4 | 31 | 0.6812 | 10,178 (1440) | 0.7331 | 0.7613 | 0.7160 [0.7032, 0.7280] | 0.658/0.783/0.843 | 0.0741 |
| T1_noAPOE | 3 | 0.6793 | 10,178 (1440) | 0.3070 | 0.3699 | 0.2496 [0.2327, 0.2652] | 0.000/0.622/0.487 | 0.0802 |

## 3. Confirmation Forecasting (`Model B` vs Persistence & Slope; $p_{\text{Holm}}$ in `confirmation`, $m=8$)
| Target | Horizon | N (Subj.) | Conf MAE [95% CI] | Pers MAE | Slope MAE | $\Delta$ vs Pers [95% CI] | $p_{\text{perm}}$ | $p_{\text{Holm}}$ ($m=8$) | 90% Mondrian Cov (%) |
|---|---:|---|---:|---:|---:|---|---:|---:|---:|
| MMSE | 6m | 2,007 (702) | 1.3047 [1.2277, 1.3876] | 1.4325 | 1.6705 | -0.1278 [-0.1742, -0.0807] | 0.00010 | — | 90.03% |
| CDGLOBAL | 6m | 1,987 (698) | 0.0835 [0.0722, 0.0941] | 0.0659 | 0.0815 | +0.0176 [+0.0142, +0.0214] | 0.00010 | — | 79.67% |
| TOTSCORE | 6m | 1,300 (699) | 2.6881 [2.5474, 2.8410] | 2.7451 | 3.5017 | -0.0570 [-0.1530, +0.0414] | 0.24358 | — | 91.38% |
| MMSE | 12m | 3,199 (915) | 1.4929 [1.4108, 1.5672] | 1.6633 | 2.0286 | -0.1705 [-0.2128, -0.1265] | 0.00010 | 0.00080 | 88.93% |
| CDGLOBAL | 12m | 3,342 (940) | 0.1210 [0.1111, 0.1312] | 0.1215 | 0.1480 | -0.0005 [-0.0040, +0.0025] | 0.76222 | — | 86.71% |
| TOTSCORE | 12m | 2,321 (911) | 2.7568 [2.6227, 2.8796] | 2.9924 | 4.0487 | -0.2356 [-0.3206, -0.1433] | 0.00010 | 0.00080 | 91.38% |
| MMSE | 24m | 2,826 (864) | 1.4499 [1.3632, 1.5409] | 1.6154 | 2.1465 | -0.1654 [-0.2246, -0.1123] | 0.00010 | 0.00080 | 89.77% |
| CDGLOBAL | 24m | 2,995 (902) | 0.1328 [0.1206, 0.1442] | 0.1417 | 0.1632 | -0.0089 [-0.0151, -0.0028] | 0.00540 | — | 86.81% |
| TOTSCORE | 24m | 2,019 (855) | 2.8159 [2.6621, 2.9752] | 3.1164 | 4.8434 | -0.3005 [-0.4239, -0.1935] | 0.00010 | 0.00080 | 91.23% |

## 4. Confirmation Conversion (`Primary` & `Secondary`; $p_{\text{Holm}}$ for `C3` in `confirmation`, $m=8$)
| Role | Horizon | N (Ev., Subj.) | AUROC [95% CI] | PR-AUC | BSS | ECE | $\Delta$ vs Stage+MMSE ($p_{\text{Holm}}$) | $\Delta$ vs Stage-only ($p_{\text{Holm}}$) | Flag |
|---|---:|---|---:|---:|---:|---:|---|---|---|
| Primary: AD-only (MCI) | 6m | 1,251 (74, 357) | 0.7520 [0.7034, 0.7982] | 0.1629 | +0.0318 | 0.0247 | +0.0704 (raw 0.05839) | +0.2520 (raw 0.00010) | Pass |
| Secondary: AD-only (CN+MCI) | 6m | 2,244 (81, 628) | 0.8106 [0.7607, 0.8520] | 0.1460 | +0.0577 | 0.0070 | +0.0227 (raw 0.21628) | +0.1259 (raw 0.00010) | Pass |
| Primary: AD-only (MCI) | 12m | 2,152 (198, 538) | 0.7885 [0.7567, 0.8191] | 0.3435 | +0.1449 | 0.0118 | +0.0884 (0.00080) | +0.2885 (0.00080) | Pass |
| Secondary: AD-only (CN+MCI) | 12m | 4,172 (205, 1041) | 0.8714 [0.8505, 0.8935] | 0.3322 | +0.1762 | 0.0041 | +0.0409 (raw 0.00080) | +0.1347 (raw 0.00010) | Pass |
| Primary: AD-only (MCI) | 24m | 1,529 (258, 446) | 0.7624 [0.7368, 0.7883] | 0.5059 | +0.1956 | 0.0477 | +0.0186 (0.41306) | +0.2624 (0.00080) | Pass |
| Secondary: AD-only (CN+MCI) | 24m | 3,092 (265, 885) | 0.8714 [0.8496, 0.8908] | 0.4910 | +0.2617 | 0.0201 | +0.0066 (raw 0.54995) | +0.1094 (raw 0.00010) | Pass |

## 5. Pre-Specified Replication Summary (`PRESPEC.md` Claims C1–C4)
| Claim ID | Description | E00f Main Test | E09 Confirmation | $p_{\text{Holm}}$ ($m=8$) | Replicates? | Flags |
|---|---|---|---|---|---|---|
| C1_T2b | Staging T2b Macro-F1 (CI overlap) & ECE<=0.05 (T2b..T4) | 0.7623 [0.7391, 0.7834] (ECE=0.0151) | 0.7189 [0.7045, 0.7324] (ECE=0.0317) | N/A (no threshold) | **No** | CI_overlap=False; ECE_T2b/T3/T4=0.0317/0.0387/0.0741 |
| C1_T4 | Staging T4 Macro-F1 (CI overlap) & ECE<=0.05 (T2b..T4) | 0.7907 [0.7712, 0.8096] (ECE=0.0214) | 0.7160 [0.7032, 0.7280] (ECE=0.0741) | N/A (no threshold) | **No** | CI_overlap=False; ECE_T2b/T3/T4=0.0317/0.0387/0.0741 |
| C1_ECE_T3 | Staging T3 calibration ECE <= 0.05 | ECE=0.0218 | ECE=0.0387 (F1=0.7174 [0.7032, 0.7306]) | N/A (no threshold) | **Yes** | Part of C1 ECE<=0.05 at T2b and above |
| C2_MMSE_12m | Forecast MMSE @ 12m beats Persistence (delta MAE < 0) | MAE 1.4702 (delta=-0.1324 [-0.2184, -0.0483]) | MAE 1.4929 (delta=-0.1705 [-0.2128, -0.1265]) | 0.00080 (raw=0.00010) | **Yes** | Pass |
| C2_MMSE_24m | Forecast MMSE @ 24m beats Persistence (delta MAE < 0) | MAE 1.5561 (delta=-0.1826 [-0.3039, -0.0645]) | MAE 1.4499 (delta=-0.1654 [-0.2246, -0.1123]) | 0.00080 (raw=0.00010) | **Yes** | Pass |
| C2_TOTSCORE_12m | Forecast TOTSCORE @ 12m beats Persistence (delta MAE < 0) | MAE 2.9458 (delta=-0.2778 [-0.4260, -0.1397]) | MAE 2.7568 (delta=-0.2356 [-0.3206, -0.1433]) | 0.00080 (raw=0.00010) | **Yes** | Pass |
| C2_TOTSCORE_24m | Forecast TOTSCORE @ 24m beats Persistence (delta MAE < 0) | MAE 3.1286 (delta=-0.5366 [-0.7783, -0.3015]) | MAE 2.8159 (delta=-0.3005 [-0.4239, -0.1935]) | 0.00080 (raw=0.00010) | **Yes** | Pass |
| C3_MCI_12m_Stage+MMSE_LogReg | Primary AD-only (MCI) @12m AUROC vs Stage+MMSE_LogReg | AUROC 0.8590 (delta=+0.1053 [+0.0464, +0.1717]) | AUROC 0.7885 (delta=+0.0884 [+0.0495, +0.1289]) | 0.00080 (raw=0.00010) | **Yes** | Pass |
| C3_MCI_12m_Stage_only_LogReg | Primary AD-only (MCI) @12m AUROC vs Stage_only_LogReg | AUROC 0.8590 (delta=+0.3590 [+0.3175, +0.4030]) | AUROC 0.7885 (delta=+0.2885 [+0.2567, +0.3191]) | 0.00080 (raw=0.00010) | **Yes** | Pass |
| C3_MCI_24m_Stage+MMSE_LogReg | Primary AD-only (MCI) @24m AUROC vs Stage+MMSE_LogReg | AUROC 0.8397 (delta=+0.0898 [+0.0293, +0.1481]) | AUROC 0.7624 (delta=+0.0186 [-0.0179, +0.0579]) | 0.41306 (raw=0.41306) | **No** | Pass |
| C3_MCI_24m_Stage_only_LogReg | Primary AD-only (MCI) @24m AUROC vs Stage_only_LogReg | AUROC 0.8397 (delta=+0.3397 [+0.2818, +0.3922]) | AUROC 0.7624 (delta=+0.2624 [+0.2368, +0.2883]) | 0.00080 (raw=0.00010) | **Yes** | Pass |
| C4_CSF | CSF (T3 vs T2b) [ABETA non-null] [No threshold] | delta=+0.0140 [-0.0014, +0.0314] (p=0.0915) | delta=-0.0121 [-0.0229, -0.0020] (p=0.0221) | N/A (no threshold) | **Descriptive only** | Opposite/null direction |
| C4_MRI | MRI (T4 vs T2b) [mri_obs==1] [No threshold] | delta=+0.0317 [+0.0122, +0.0522] (p=0.0026) | delta=+0.0335 [+0.0235, +0.0429] (p=0.0001) | N/A (no threshold) | **Descriptive only** | Pass (>=100 subj); same direction |
| C4_APOE | APOE (T1 vs T1_noAPOE) [all visits] [No threshold] | delta=+0.0598 [+0.0129, +0.1008] (p=0.0102) | delta=+0.0996 [+0.0762, +0.1230] (p=0.0001) | N/A (no threshold) | **Descriptive only** | Pass (>=100 subj); same direction |

## 6. Enrollment-Cohort Distribution Shift (`Development` vs `Confirmation`)
| Cohort Slice | Subj. | Visits | Entry Age | Female % | Edu (yr) | APOE4 Carrier % | Baseline CN/MCI/AD (%) | CSF % | MRI % |
|---|---:|---:|---|---:|---|---:|---|---:|---:|
| Development (ADNI1+GO) | 913 | 9,431 | 74.64 +/- 7.12 | 43.0% | 15.58 +/- 2.99 | 47.26% | 24.8/56.3/18.9 | 18.1% | 72.0% |
|   - dev_train (85%) | 776 | 8,040 | 74.62 +/- 7.27 | 41.6% | 15.66 +/- 2.97 | 47.87% | 24.7/56.3/18.9 | 18.3% | 71.7% |
|   - dev_val (15%) | 137 | 1,391 | 74.71 +/- 6.16 | 51.1% | 15.09 +/- 3.05 | 43.8% | 24.8/56.2/19.0 | 17.5% | 74.3% |
| Confirmation (ADNI2+3) | 1,440 | 10,178 | 71.70 +/- 7.25 | 51.3% | 16.36 +/- 2.49 | 43.26% | 46.0/40.3/13.8 | 16.4% | 67.9% |
|   - ADNI2 | 759 | 6,782 | 72.63 +/- 7.08 | 48.4% | 16.31 +/- 2.62 | 45.76% | 37.9/44.8/17.3 | 24.6% | 73.2% |
|   - ADNI3 | 681 | 3,396 | 70.66 +/- 7.31 | 54.6% | 16.42 +/- 2.34 | 40.42% | 54.9/35.2/9.8 | 0.0% | 57.2% |
| Excluded Missing ORIGPROT | 681 | 1,446 | 69.52 +/- 7.73 | 59.2% | 15.87 +/- 2.86 | 46.31% | 49.9/39.1/11.0 | 0.0% | 1.7% |
