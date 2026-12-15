# Single Source of Truth: Citability Registry (`numbers_final.md` — Locked E00c)

- **Locked Decisions Reference:** `experiments/E00c_lock/DECISIONS.md`
- **Seed / Resampling:** `seed=42`, `B=1000` patient-cluster bootstraps, `P=10000` cluster permutations.
- **`split_manifest.csv` SHA-256:** `e83576e288b0785e658462ac85f4378ef35891799e8ab213e3b61edd4fc0ff2c`
- **`E00b_closeout/run.py` SHA-256:** `bc574887d2324a7ace79aeeea59ec0d94c73f369d21aa2f1db138cdbda2b5174`
- **`E00c_lock/run.py` SHA-256:** `7f6934d653505844ff150cf14f28c1cb0e29ada207224b345156f69ee802e7a2`

## Table 1: Cohort & Partition (`unified_visits.parquet` + `splits.json`)
| Partition | Subjects | Raw Visits | Time-Axis Valid-DX Visits |
|---|---:|---:|---:|
| Train | 2,123 | 15,643 | 14,871 |
| Val | 455 | 3,331 | 3,162 |
| Test | 456 | 3,194 | 3,022 |
| **Total** | **3,034** | **22,168** | **21,055** |

## Table 5 (Locked Main): Tier-Specific Cross-Sectional Staging (`N=3,022` test visits, `456` subjects)
| Tier | Feats | Val $T$ | Tier-Specific Acc / BalAcc / Macro-F1 [95% CI] / Recalls (CN/MCI/AD) / ECE | Unified `stager_model.cbm` Masked F1 (ECE) |
|---|---:|---:|---|---|
| T1 | 4 | 0.6990 | 0.4120 / 0.3936 / **0.3765** [0.3325, 0.4203] / 0.223/0.639/0.319 / 0.0228 | 0.1889 (0.0999) |
| T1b | 5 | 0.9620 | 0.5678 / 0.5844 / **0.5692** [0.5354, 0.6039] / 0.441/0.641/0.671 / 0.0265 | 0.1889 (0.2851) |
| T2a | 7 | 0.5626 | 0.7634 / 0.7471 / **0.7484** [0.7265, 0.7713] / 0.844/0.732/0.664 / 0.0231 | 0.7496 (0.0280) |
| T2b | 10 | 1.0268 | 0.7776 / 0.7704 / **0.7660** [0.7451, 0.7881] / 0.809/0.768/0.734 / 0.0101 | 0.7563 (0.0206) |
| T3 | 15 | 0.9908 | 0.7809 / 0.7749 / **0.7704** [0.7502, 0.7933] / 0.813/0.768/0.744 / 0.0183 | 0.7549 (0.0191) |
| T4 | 31 | 0.8554 | 0.7836 / 0.7708 / **0.7725** [0.7526, 0.7930] / 0.838/0.768/0.707 / 0.0192 | 0.7725 (0.0192) |

## Table 6 & 7 (Locked): Model B Multi-Horizon Forecasting (`exp10` Level CatBoost Regressors)
| Target | Horizon | N Anchors (Subj.) | Test MAE [95% CI] | Persistence MAE | Slope MAE | $p_{\text{perm}}$ | $p_{\text{Holm}}$ (`forecasting`, $m=13$) |
|---|---:|---:|---:|---:|---:|---:|---:|
| MMSE | 6m | 755 (225) | 1.3847 [1.2613, 1.5128] | 1.4252 | 1.7807 | 0.2745 | 1.0000 |
| CDGLOBAL | 6m | 748 (225) | 0.0642 [0.0490, 0.0800] | 0.0608 | 0.0803 | 0.2063 | 1.0000 |
| TOTSCORE | 6m | 527 (225) | 2.8408 [2.6089, 3.0748] | 2.9280 | 3.9725 | 0.2229 | 1.0000 |
| MMSE | 12m | 1,135 (266) | 1.4652 [1.3535, 1.5806] | 1.6026 | 2.1077 | 0.0016 | 0.0176 |
| CDGLOBAL | 12m | 1,140 (271) | 0.1133 [0.0972, 0.1297] | 0.1118 | 0.1391 | 0.6753 | 1.0000 |
| TOTSCORE | 12m | 872 (265) | 2.9025 [2.6908, 3.1494] | 3.2236 | 4.8278 | 0.0001 | 0.0013 |
| MMSE | 24m | 880 (223) | 1.5603 [1.4028, 1.7252] | 1.7386 | 2.4077 | 0.0033 | 0.0330 |
| CDGLOBAL | 24m | 887 (233) | 0.1385 [0.1152, 0.1652] | 0.1522 | 0.1875 | 0.0284 | 0.2556 |
| TOTSCORE | 24m | 664 (220) | 3.1195 [2.8243, 3.4406] | 3.6651 | 6.2532 | 0.0001 | 0.0013 |

## Table 8 (Locked Hierarchy): Conversion Endpoints (Primary -> Secondary -> Supplementary)
| Locked Role (`definition`) | Horizon | N Anchors (Events, Subj.) | AUROC [95% CI] | PR-AUC | BSS | ECE | JT z ($p_{\text{inc}}$) |
|---|---:|---|---:|---:|---:|---:|---:|
| Primary: AD-only (MCI) (`iii_AD_only_MCI_only`) | 6m | 527 (25, 134) | 0.7826 [0.6931, 0.8752] | 0.1490 | +0.0216 | 0.0178 | 3.44 (2.93e-04) |
| Primary: AD-only (MCI) (`iii_AD_only_MCI_only`) | 12m | 707 (74, 165) | 0.8503 [0.8056, 0.8947] | 0.4548 | +0.2036 | 0.0258 | 8.21 (1.08e-16) |
| Primary: AD-only (MCI) (`iii_AD_only_MCI_only`) | 24m | 523 (109, 130) | 0.8299 [0.7752, 0.8852] | 0.5952 | +0.2434 | 0.0455 | 9.79 (6.26e-23) |
| Secondary: AD-only (CN+MCI) (`ii_AD_only_CN_MCI`) | 6m | 864 (28, 195) | 0.8041 [0.7131, 0.8899] | 0.1597 | +0.0575 | 0.0106 | 3.47 (2.64e-04) |
| Secondary: AD-only (CN+MCI) (`ii_AD_only_CN_MCI`) | 12m | 1,239 (77, 277) | 0.8906 [0.8569, 0.9241] | 0.4290 | +0.2187 | 0.0100 | 8.56 (5.50e-18) |
| Secondary: AD-only (CN+MCI) (`ii_AD_only_CN_MCI`) | 24m | 937 (109, 217) | 0.9110 [0.8754, 0.9416] | 0.5885 | +0.3104 | 0.0214 | 11.75 (3.57e-32) |
| Supplementary: Diagnostic worsening (CN+MCI) (`i_any_worsening_CN_MCI`) | 6m | 864 (46, 195) | 0.6239 [0.5357, 0.7087] | 0.1158 | +0.0089 | 0.0111 | 1.88 (2.98e-02) |
| Supplementary: Diagnostic worsening (CN+MCI) (`i_any_worsening_CN_MCI`) | 12m | 1,239 (109, 277) | 0.7615 [0.7031, 0.8188] | 0.3576 | +0.1379 | 0.0198 | 7.14 (4.83e-13) |
| Supplementary: Diagnostic worsening (CN+MCI) (`i_any_worsening_CN_MCI`) | 24m | 937 (143, 217) | 0.8111 [0.7564, 0.8611] | 0.5112 | +0.2088 | 0.0221 | 10.37 (1.77e-25) |

## Table 9: Sequence Comparison (`N=2,130` test windows, `350` subjects)
| Task | Model | Acc % [95% CI] | Macro-F1 % | CE Loss |
|---|---|---:|---:|---:|
| next_visit | BiLSTM_ZeroFill | 84.37% [81.95, 86.68] | 83.14% | 0.4183 |
| next_visit | BiLSTM_SentinelMask_neg999 | 83.19% [80.79, 85.56] | 82.09% | 0.4308 |
| next_visit | BiLSTM_BinaryMask | 84.32% [81.76, 86.84] | 83.15% | 0.4073 |
| next_visit | GRU_BinaryMask | 84.13% [81.52, 86.62] | 82.95% | 0.4092 |
| next_visit | CatBoost_NativeNaN | 83.90% [81.26, 86.41] | 83.01% | 0.4068 |
| next_visit | Persistence_prev_DX | 90.61% [89.04, 92.10] | 89.84% | 1.2972 |
| current_visit | BiLSTM_ZeroFill | 84.69% [82.32, 86.99] | 83.80% | 0.3891 |
| current_visit | BiLSTM_SentinelMask_neg999 | 84.41% [82.17, 86.63] | 83.71% | 0.4026 |
| current_visit | BiLSTM_BinaryMask | 86.24% [83.91, 88.50] | 85.39% | 0.3701 |
| current_visit | GRU_BinaryMask | 85.26% [82.81, 87.43] | 84.60% | 0.3818 |
| current_visit | CatBoost_NativeNaN | 86.53% [84.30, 88.64] | 85.81% | 0.3591 |
| current_visit | Persistence_prev_DX | 90.61% [89.04, 92.10] | 89.84% | 1.2972 |

## Table 10 (Locked Four Holm Families): Paired Contrasts (`staging`=4, `forecasting`=13, `conversion`=18, `sequence`=10)
| Family ($m$) | Contrast | Metric | N Units (Subj.) | Delta [95% CI] | $p_{\text{perm}}$ | $p_{\text{Holm}}$ | CI/p Disagree? |
|---|---|---|---:|---|---:|---:|---|
| staging (4) | Staging: CSF (T3 vs T2b) [ABETA non-null] | Macro-F1 | 486 (178) | +0.0135 [-0.0009, +0.0320] | 0.1078 | 0.1545 | No |
| staging (4) | Staging: Isolated MRI (T2b+MRI vs T2b) [mri_obs==1] | Macro-F1 | 1,996 (344) | +0.0201 [+0.0014, +0.0396] | 0.0515 | 0.1545 | CI/p |
| staging (4) | Staging: Multimodal (T4 vs T2b) [mri_obs==1] | Macro-F1 | 1,996 (344) | +0.0267 [+0.0080, +0.0460] | 0.0126 | 0.0504 | CI/Holm |
| staging (4) | Staging: Complete CSF+MRI (T4 vs T2b) [ABETA & mri_obs==1] | Macro-F1 | 472 (177) | +0.0220 [+0.0000, +0.0453] | 0.0678 | 0.1545 | No |
| forecasting (13) | Forecast 12m MMSE: +MRI vs Base (all valid test anchors) | MAE | 1,135 (266) | -0.0103 [-0.0401, +0.0216] | 0.5438 | 1.0000 | No |
| forecasting (13) | Forecast 12m MMSE: +MRI vs Base (mri_obs==1 anchors only) | MAE | 978 (246) | -0.0136 [-0.0477, +0.0204] | 0.4266 | 1.0000 | No |
| forecasting (13) | Forecast 12m MMSE: +Vitals vs Base (all valid test anchors) | MAE | 1,135 (266) | +0.0037 [-0.0171, +0.0246] | 0.7141 | 1.0000 | No |
| forecasting (13) | Forecast 12m MMSE: +Vitals vs Base (vitals_obs==1 anchors only) | MAE | 1,127 (263) | -0.0002 [-0.0195, +0.0207] | 0.9857 | 1.0000 | No |
| forecasting (13) | MMSE@6m vs Persistence | delta_MAE | 755 (225) | -0.0405 [-0.1102, +0.0341] | 0.2745 | 1.0000 | No |
| forecasting (13) | CDGLOBAL@6m vs Persistence | delta_MAE | 748 (225) | +0.0033 [-0.0014, +0.0085] | 0.2063 | 1.0000 | No |
| forecasting (13) | TOTSCORE@6m vs Persistence | delta_MAE | 527 (225) | -0.0872 [-0.2270, +0.0530] | 0.2229 | 1.0000 | No |
| forecasting (13) | MMSE@12m vs Persistence | delta_MAE | 1,135 (266) | -0.1374 [-0.2224, -0.0560] | 0.0016 | 0.0176 | No |
| forecasting (13) | CDGLOBAL@12m vs Persistence | delta_MAE | 1,140 (271) | +0.0014 [-0.0051, +0.0077] | 0.6753 | 1.0000 | No |
| forecasting (13) | TOTSCORE@12m vs Persistence | delta_MAE | 872 (265) | -0.3211 [-0.4862, -0.1794] | 0.0001 | 0.0013 | No |
| forecasting (13) | MMSE@24m vs Persistence | delta_MAE | 880 (223) | -0.1783 [-0.2925, -0.0676] | 0.0033 | 0.0330 | No |
| forecasting (13) | CDGLOBAL@24m vs Persistence | delta_MAE | 887 (233) | -0.0137 [-0.0267, -0.0020] | 0.0284 | 0.2556 | CI/Holm |
| forecasting (13) | TOTSCORE@24m vs Persistence | delta_MAE | 664 (220) | -0.5456 [-0.7967, -0.3059] | 0.0001 | 0.0013 | No |
| conversion (18) | Primary: AD-only (MCI) @6m vs Stage+MMSE_LogReg | delta_AUROC | 527 (134) | +0.0883 [+0.0139, +0.1815] | 0.0164 | 0.0820 | CI/Holm |
| conversion (18) | Primary: AD-only (MCI) @6m vs Stage_only_LogReg | delta_AUROC | 527 (134) | +0.2826 [+0.1931, +0.3752] | 0.0001 | 0.0018 | No |
| conversion (18) | Primary: AD-only (MCI) @12m vs Stage+MMSE_LogReg | delta_AUROC | 707 (165) | +0.0966 [+0.0397, +0.1541] | 0.0002 | 0.0020 | No |
| conversion (18) | Primary: AD-only (MCI) @12m vs Stage_only_LogReg | delta_AUROC | 707 (165) | +0.3503 [+0.3056, +0.3947] | 0.0001 | 0.0018 | No |
| conversion (18) | Primary: AD-only (MCI) @24m vs Stage+MMSE_LogReg | delta_AUROC | 523 (130) | +0.0801 [+0.0223, +0.1355] | 0.0048 | 0.0288 | No |
| conversion (18) | Primary: AD-only (MCI) @24m vs Stage_only_LogReg | delta_AUROC | 523 (130) | +0.3299 [+0.2752, +0.3852] | 0.0001 | 0.0018 | No |
| conversion (18) | Secondary: AD-only (CN+MCI) @6m vs Stage+MMSE_LogReg | delta_AUROC | 864 (195) | +0.0571 [+0.0062, +0.1183] | 0.0430 | 0.0860 | CI/Holm |
| conversion (18) | Secondary: AD-only (CN+MCI) @6m vs Stage_only_LogReg | delta_AUROC | 864 (195) | +0.1579 [+0.0848, +0.2229] | 0.0007 | 0.0056 | No |
| conversion (18) | Secondary: AD-only (CN+MCI) @12m vs Stage+MMSE_LogReg | delta_AUROC | 1,239 (277) | +0.0511 [+0.0208, +0.0837] | 0.0020 | 0.0140 | No |
| conversion (18) | Secondary: AD-only (CN+MCI) @12m vs Stage_only_LogReg | delta_AUROC | 1,239 (277) | +0.1824 [+0.1485, +0.2147] | 0.0001 | 0.0018 | No |
| conversion (18) | Secondary: AD-only (CN+MCI) @24m vs Stage+MMSE_LogReg | delta_AUROC | 937 (217) | +0.0361 [+0.0045, +0.0649] | 0.0165 | 0.0820 | CI/Holm |
| conversion (18) | Secondary: AD-only (CN+MCI) @24m vs Stage_only_LogReg | delta_AUROC | 937 (217) | +0.1610 [+0.1229, +0.2004] | 0.0001 | 0.0018 | No |
| conversion (18) | Supplementary: Any worsening (CN+MCI) @6m vs Stage+MMSE_LogReg | delta_AUROC | 864 (195) | -0.0297 [-0.1083, +0.0490] | 0.4310 | 0.4310 | No |
| conversion (18) | Supplementary: Any worsening (CN+MCI) @6m vs Stage_only_LogReg | delta_AUROC | 864 (195) | +0.1590 [+0.0941, +0.2155] | 0.0001 | 0.0018 | No |
| conversion (18) | Supplementary: Any worsening (CN+MCI) @12m vs Stage+MMSE_LogReg | delta_AUROC | 1,239 (277) | +0.0602 [+0.0101, +0.1124] | 0.0200 | 0.0820 | CI/Holm |
| conversion (18) | Supplementary: Any worsening (CN+MCI) @12m vs Stage_only_LogReg | delta_AUROC | 1,239 (277) | +0.2022 [+0.1632, +0.2395] | 0.0001 | 0.0018 | No |
| conversion (18) | Supplementary: Any worsening (CN+MCI) @24m vs Stage+MMSE_LogReg | delta_AUROC | 937 (217) | +0.0821 [+0.0407, +0.1224] | 0.0002 | 0.0020 | No |
| conversion (18) | Supplementary: Any worsening (CN+MCI) @24m vs Stage_only_LogReg | delta_AUROC | 937 (217) | +0.1907 [+0.1436, +0.2409] | 0.0001 | 0.0018 | No |
| sequence (10) | [next_visit] BinaryMask BiLSTM vs ZeroFill BiLSTM | delta_Acc_pct | 2,130 (350) | -0.0500 [-1.1100, +0.9500] | 1.0000 | 1.0000 | No |
| sequence (10) | [next_visit] BinaryMask BiLSTM vs Sentinel BiLSTM | delta_Acc_pct | 2,130 (350) | +1.1300 [+0.0900, +2.2300] | 0.0467 | 0.1868 | CI/Holm |
| sequence (10) | [next_visit] CatBoost vs ZeroFill BiLSTM | delta_Acc_pct | 2,130 (350) | -0.4700 [-1.6700, +0.7300] | 0.4784 | 0.9569 | No |
| sequence (10) | [next_visit] CatBoost vs Sentinel BiLSTM | delta_Acc_pct | 2,130 (350) | +0.7000 [-0.5700, +1.8800] | 0.3025 | 0.9074 | No |
| sequence (10) | [next_visit] Persistence vs CatBoost | delta_Acc_pct | 2,130 (350) | +6.7100 [+4.6400, +9.0900] | 0.0001 | 0.0010 | No |
| sequence (10) | [current_visit] BinaryMask BiLSTM vs ZeroFill BiLSTM | delta_Acc_pct | 2,130 (350) | +1.5500 [+0.6700, +2.5000] | 0.0010 | 0.0070 | No |
| sequence (10) | [current_visit] BinaryMask BiLSTM vs Sentinel BiLSTM | delta_Acc_pct | 2,130 (350) | +1.8300 [+0.6500, +2.9900] | 0.0029 | 0.0145 | No |
| sequence (10) | [current_visit] CatBoost vs ZeroFill BiLSTM | delta_Acc_pct | 2,130 (350) | +1.8300 [+0.8100, +2.9700] | 0.0015 | 0.0090 | No |
| sequence (10) | [current_visit] CatBoost vs Sentinel BiLSTM | delta_Acc_pct | 2,130 (350) | +2.1100 [+1.0800, +3.1600] | 0.0007 | 0.0056 | No |
| sequence (10) | [current_visit] Persistence vs CatBoost | delta_Acc_pct | 2,130 (350) | +4.0800 [+2.0900, +6.1400] | 0.0006 | 0.0054 | No |
