# Single Source of Truth: Citability Registry (`numbers_final.md` — `E00e_retrain`, Corrected APOE)

- **Rules & Provenance:** `experiments/E00e_retrain/RULES.md`, `experiments/E00e_retrain/CHECK.md`
- **Seed / Resampling:** `seed=42`, `B=1000` patient-cluster bootstraps, `P=10000` cluster permutations.
- **`unified_visits_corrected.parquet` SHA-256:** `9dfffd932ea92f10f3275b1d8d2cd0886f9c91b05ad885694d5a2c3b2ab43cf2`
- **`split_manifest.csv` SHA-256:** `e83576e288b0785e658462ac85f4378ef35891799e8ab213e3b61edd4fc0ff2c`
- **`E00e_retrain/run_all.py` SHA-256:** `076b75e772c6a219d0a24645c02083e746e5cf17f50aa45800192fdffd6aea99`

## Table 5 (Retrained): Tier-Specific Cross-Sectional Staging (`N=3,022` test visits, `456` subjects)
| Tier | Feats | Val $T$ | Acc / BalAcc / Macro-F1 [95% CI] / Recalls (CN/MCI/AD) / ECE | Unified Masked F1 (ECE) |
|---|---:|---:|---|---|
| T1 | 4 | 0.7324 | 0.4705 / 0.4749 / **0.4625** [0.4172, 0.5054] / 0.345/0.576/0.503 / 0.0223 | 0.3305 (0.1260) |
| T1b | 5 | 0.8366 | 0.5705 / 0.5945 / **0.5759** [0.5425, 0.6101] / 0.466/0.602/0.715 / 0.0226 | 0.3119 (0.2424) |
| T2a | 7 | 0.9169 | 0.7733 / 0.7692 / **0.7611** [0.7369, 0.7832] / 0.857/0.707/0.744 / 0.0213 | 0.7633 (0.0356) |
| T2b | 10 | 0.9124 | 0.7806 / 0.7795 / **0.7717** [0.7492, 0.7920] / 0.857/0.712/0.769 / 0.0202 | 0.7704 (0.0349) |
| T3 | 15 | 0.9730 | 0.7839 / 0.7833 / **0.7754** [0.7532, 0.7952] / 0.849/0.725/0.776 / 0.0112 | 0.7717 (0.0193) |
| T4 | 31 | 0.9575 | 0.7955 / 0.7918 / **0.7872** [0.7677, 0.8058] / 0.844/0.760/0.771 / 0.0209 | 0.7872 (0.0209) |

## Part 4: Pre-Specified APOE Contribution Test (`N=3,022`, `456` subjects)
| Contrast | Without APOE F1 | With APOE F1 | Delta Macro-F1 [95% CI] | $p_{\text{perm}}$ | $p_{\text{Holm}}$ (`staging`, $m=6$) |
|---|---:|---:|---|---:|---:|
| Staging: APOE in T1 (T1 vs T1_noAPOE) | 0.3837 | 0.4625 | +0.0788 [+0.0294, +0.1231] | 0.0015 | 0.0090 |
| Staging: APOE in T2b (T2b vs T2b_noAPOE) | 0.7650 | 0.7717 | +0.0067 [-0.0125, +0.0255] | 0.4850 | 0.4850 |

## Table 6 & 7 (Retrained): Model B Multi-Horizon Forecasting
| Target | Horizon | N Anchors (Subj.) | Test MAE [95% CI] | Persistence MAE | Slope MAE | $p_{\text{perm}}$ | $p_{\text{Holm}}$ (`forecasting`, $m=13$) |
|---|---:|---:|---:|---:|---:|---:|---:|
| MMSE | 6m | 755 (225) | 1.3699 [1.2469, 1.4979] | 1.4252 | 1.7807 | 0.1446 | 1.0000 |
| CDGLOBAL | 6m | 748 (225) | 0.0639 [0.0488, 0.0797] | 0.0608 | 0.0803 | 0.2901 | 1.0000 |
| TOTSCORE | 6m | 527 (225) | 2.8003 [2.5653, 3.0440] | 2.9280 | 3.9725 | 0.0608 | 0.4863 |
| MMSE | 12m | 1,135 (266) | 1.4667 [1.3499, 1.5851] | 1.6026 | 2.1077 | 0.0024 | 0.0264 |
| CDGLOBAL | 12m | 1,140 (271) | 0.1129 [0.0971, 0.1299] | 0.1118 | 0.1391 | 0.7397 | 1.0000 |
| TOTSCORE | 12m | 872 (265) | 2.9270 [2.7129, 3.1762] | 3.2236 | 4.8278 | 0.0002 | 0.0024 |
| MMSE | 24m | 880 (223) | 1.5525 [1.3982, 1.7120] | 1.7386 | 2.4077 | 0.0037 | 0.0370 |
| CDGLOBAL | 24m | 887 (233) | 0.1386 [0.1151, 0.1653] | 0.1522 | 0.1875 | 0.0306 | 0.2754 |
| TOTSCORE | 24m | 664 (220) | 3.0713 [2.7955, 3.3774] | 3.6651 | 6.2532 | 0.0001 | 0.0013 |

## Table 8 (Retrained): Conversion Endpoints (Primary -> Secondary -> Supplementary)
| Locked Role | Horizon | N (Ev., Subj.) | AUROC [95% CI] | PR-AUC | BSS | ECE | JT z ($p_{\text{inc}}$) |
|---|---:|---|---:|---:|---:|---:|---:|
| Primary: AD-only (MCI) | 6m | 527 (25, 134) | 0.7810 [0.6909, 0.8697] | 0.1562 | +0.0320 | 0.0242 | 3.44 (2.92e-04) |
| Secondary: AD-only (CN+MCI) | 6m | 864 (28, 195) | 0.8304 [0.7597, 0.9016] | 0.1477 | +0.0507 | 0.0172 | 3.83 (6.37e-05) |
| Supplementary: Diagnostic worsening (CN+MCI) | 6m | 864 (46, 195) | 0.6147 [0.5215, 0.7071] | 0.1054 | +0.0054 | 0.0095 | 1.72 (4.27e-02) |
| Primary: AD-only (MCI) | 12m | 707 (74, 165) | 0.8549 [0.8099, 0.8985] | 0.4257 | +0.1923 | 0.0229 | 8.36 (3.03e-17) |
| Secondary: AD-only (CN+MCI) | 12m | 1,239 (77, 277) | 0.8994 [0.8664, 0.9312] | 0.4168 | +0.2162 | 0.0143 | 8.63 (3.10e-18) |
| Supplementary: Diagnostic worsening (CN+MCI) | 12m | 1,239 (109, 277) | 0.7619 [0.7025, 0.8237] | 0.3492 | +0.1380 | 0.0120 | 7.20 (3.11e-13) |
| Primary: AD-only (MCI) | 24m | 523 (109, 130) | 0.8448 [0.7881, 0.8945] | 0.5837 | +0.2573 | 0.0382 | 10.29 (3.93e-25) |
| Secondary: AD-only (CN+MCI) | 24m | 937 (109, 217) | 0.9173 [0.8842, 0.9463] | 0.5708 | +0.3229 | 0.0177 | 11.81 (1.68e-32) |
| Supplementary: Diagnostic worsening (CN+MCI) | 24m | 937 (143, 217) | 0.8103 [0.7549, 0.8607] | 0.4989 | +0.2159 | 0.0130 | 10.31 (3.27e-25) |

## Table 10 (Four Holm Families): All `47` Paired Contrasts (`staging`=6, `forecasting`=13, `conversion`=18, `sequence`=10)
| Family ($m$) | Contrast | Metric | N (Subj.) | Delta [95% CI] | $p_{\text{perm}}$ | $p_{\text{Holm}}$ | Flag |
|---|---|---|---:|---|---:|---:|---|
| staging (6) | Staging: CSF (T3 vs T2b) [ABETA non-null] | Macro-F1 | 486 (178) | +0.0176 [+0.0053, +0.0314] | 0.0078 | 0.0390 | No |
| staging (6) | Staging: Isolated MRI (T2b+MRI vs T2b) [mri_obs==1] | Macro-F1 | 1,996 (344) | +0.0182 [+0.0020, +0.0357] | 0.0381 | 0.0762 | CI/Holm |
| staging (6) | Staging: Multimodal (T4 vs T2b) [mri_obs==1] | Macro-F1 | 1,996 (344) | +0.0230 [+0.0057, +0.0416] | 0.0167 | 0.0668 | CI/Holm |
| staging (6) | Staging: Complete CSF+MRI (T4 vs T2b) [ABETA & mri_obs==1] | Macro-F1 | 472 (177) | +0.0299 [+0.0064, +0.0531] | 0.0181 | 0.0668 | CI/Holm |
| staging (6) | Staging: APOE in T1 (T1 vs T1_noAPOE) | Macro-F1 | 3,022 (456) | +0.0788 [+0.0294, +0.1231] | 0.0015 | 0.0090 | No |
| staging (6) | Staging: APOE in T2b (T2b vs T2b_noAPOE) | Macro-F1 | 3,022 (456) | +0.0067 [-0.0125, +0.0255] | 0.4850 | 0.4850 | No |
| forecasting (13) | Forecast 12m MMSE: +MRI vs Base (all valid test anchors) | MAE | 1,135 (266) | -0.0195 [-0.0511, +0.0126] | 0.2357 | 1.0000 | No |
| forecasting (13) | Forecast 12m MMSE: +MRI vs Base (mri_obs==1 anchors only) | MAE | 978 (246) | -0.0202 [-0.0558, +0.0159] | 0.2536 | 1.0000 | No |
| forecasting (13) | Forecast 12m MMSE: +Vitals vs Base (all valid test anchors) | MAE | 1,135 (266) | +0.0111 [-0.0081, +0.0313] | 0.2829 | 1.0000 | No |
| forecasting (13) | Forecast 12m MMSE: +Vitals vs Base (vitals_obs==1 anchors only) | MAE | 1,127 (263) | +0.0095 [-0.0105, +0.0295] | 0.3469 | 1.0000 | No |
| forecasting (13) | MMSE@6m vs Persistence | delta_MAE | 755 (225) | -0.0553 [-0.1307, +0.0138] | 0.1446 | 1.0000 | No |
| forecasting (13) | CDGLOBAL@6m vs Persistence | delta_MAE | 748 (225) | +0.0031 [-0.0019, +0.0086] | 0.2901 | 1.0000 | No |
| forecasting (13) | TOTSCORE@6m vs Persistence | delta_MAE | 527 (225) | -0.1277 [-0.2588, +0.0068] | 0.0608 | 0.4863 | No |
| forecasting (13) | MMSE@12m vs Persistence | delta_MAE | 1,135 (266) | -0.1359 [-0.2209, -0.0492] | 0.0024 | 0.0264 | No |
| forecasting (13) | CDGLOBAL@12m vs Persistence | delta_MAE | 1,140 (271) | +0.0011 [-0.0054, +0.0068] | 0.7397 | 1.0000 | No |
| forecasting (13) | TOTSCORE@12m vs Persistence | delta_MAE | 872 (265) | -0.2966 [-0.4527, -0.1581] | 0.0002 | 0.0024 | No |
| forecasting (13) | MMSE@24m vs Persistence | delta_MAE | 880 (223) | -0.1861 [-0.3113, -0.0719] | 0.0037 | 0.0370 | No |
| forecasting (13) | CDGLOBAL@24m vs Persistence | delta_MAE | 887 (233) | -0.0136 [-0.0261, -0.0016] | 0.0306 | 0.2754 | CI/Holm |
| forecasting (13) | TOTSCORE@24m vs Persistence | delta_MAE | 664 (220) | -0.5939 [-0.8433, -0.3462] | 0.0001 | 0.0013 | No |
| conversion (18) | Primary: AD-only (MCI) @6m vs Stage+MMSE_LogReg | delta_AUROC | 527 (134) | +0.0867 [-0.0052, +0.1923] | 0.0696 | 0.1392 | No |
| conversion (18) | Primary: AD-only (MCI) @6m vs Stage_only_LogReg | delta_AUROC | 527 (134) | +0.2810 [+0.1909, +0.3697] | 0.0001 | 0.0018 | No |
| conversion (18) | Primary: AD-only (MCI) @12m vs Stage+MMSE_LogReg | delta_AUROC | 707 (165) | +0.1012 [+0.0443, +0.1649] | 0.0002 | 0.0022 | No |
| conversion (18) | Primary: AD-only (MCI) @12m vs Stage_only_LogReg | delta_AUROC | 707 (165) | +0.3549 [+0.3099, +0.3985] | 0.0001 | 0.0018 | No |
| conversion (18) | Primary: AD-only (MCI) @24m vs Stage+MMSE_LogReg | delta_AUROC | 523 (130) | +0.0949 [+0.0333, +0.1530] | 0.0009 | 0.0056 | No |
| conversion (18) | Primary: AD-only (MCI) @24m vs Stage_only_LogReg | delta_AUROC | 523 (130) | +0.3448 [+0.2881, +0.3945] | 0.0001 | 0.0018 | No |
| conversion (18) | Secondary: AD-only (CN+MCI) @6m vs Stage+MMSE_LogReg | delta_AUROC | 864 (195) | +0.0834 [+0.0266, +0.1447] | 0.0118 | 0.0472 | No |
| conversion (18) | Secondary: AD-only (CN+MCI) @6m vs Stage_only_LogReg | delta_AUROC | 864 (195) | +0.1843 [+0.1271, +0.2398] | 0.0002 | 0.0022 | No |
| conversion (18) | Secondary: AD-only (CN+MCI) @12m vs Stage+MMSE_LogReg | delta_AUROC | 1,239 (277) | +0.0600 [+0.0260, +0.0977] | 0.0008 | 0.0056 | No |
| conversion (18) | Secondary: AD-only (CN+MCI) @12m vs Stage_only_LogReg | delta_AUROC | 1,239 (277) | +0.1913 [+0.1554, +0.2230] | 0.0001 | 0.0018 | No |
| conversion (18) | Secondary: AD-only (CN+MCI) @24m vs Stage+MMSE_LogReg | delta_AUROC | 937 (217) | +0.0424 [+0.0112, +0.0717] | 0.0037 | 0.0185 | No |
| conversion (18) | Secondary: AD-only (CN+MCI) @24m vs Stage_only_LogReg | delta_AUROC | 937 (217) | +0.1673 [+0.1300, +0.2058] | 0.0001 | 0.0018 | No |
| conversion (18) | Supplementary: Any worsening (CN+MCI) @6m vs Stage+MMSE_LogReg | delta_AUROC | 864 (195) | -0.0389 [-0.1284, +0.0541] | 0.3579 | 0.3579 | No |
| conversion (18) | Supplementary: Any worsening (CN+MCI) @6m vs Stage_only_LogReg | delta_AUROC | 864 (195) | +0.1498 [+0.0795, +0.2145] | 0.0004 | 0.0032 | No |
| conversion (18) | Supplementary: Any worsening (CN+MCI) @12m vs Stage+MMSE_LogReg | delta_AUROC | 1,239 (277) | +0.0606 [+0.0078, +0.1119] | 0.0239 | 0.0717 | CI/Holm |
| conversion (18) | Supplementary: Any worsening (CN+MCI) @12m vs Stage_only_LogReg | delta_AUROC | 1,239 (277) | +0.2025 [+0.1613, +0.2390] | 0.0001 | 0.0018 | No |
| conversion (18) | Supplementary: Any worsening (CN+MCI) @24m vs Stage+MMSE_LogReg | delta_AUROC | 937 (217) | +0.0812 [+0.0390, +0.1231] | 0.0002 | 0.0022 | No |
| conversion (18) | Supplementary: Any worsening (CN+MCI) @24m vs Stage_only_LogReg | delta_AUROC | 937 (217) | +0.1899 [+0.1447, +0.2393] | 0.0001 | 0.0018 | No |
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
