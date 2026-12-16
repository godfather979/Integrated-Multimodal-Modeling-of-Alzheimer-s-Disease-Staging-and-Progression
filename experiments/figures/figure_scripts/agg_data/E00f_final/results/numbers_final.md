# Single Source of Truth: Citability Registry (`numbers_final.md` — `E00f_final`)

- **Seed / Resampling:** `seed=42`, `B=1000` patient-cluster bootstraps, `P=10000` cluster permutations.
- **`unified_visits_final.parquet` SHA-256:** `c6cb94dd58e7f30714ca320e49968ff0e20afdba52d6dcaf7e939b7894b1ed42`
- **`split_manifest.csv` SHA-256:** `e83576e288b0785e658462ac85f4378ef35891799e8ab213e3b61edd4fc0ff2c`
- **`E00f_final/run_all.py` SHA-256:** `793a68376b58237a111a6e104104c318d45b20c199a6441396e56e3d27f0b9cb`

## Table 5 (Final): Tier-Specific Cross-Sectional Staging (`N=3,022` test visits, `456` subjects)
| Tier | Feats | Val $T$ | Acc / BalAcc / Macro-F1 [95% CI] / Recalls (CN/MCI/AD) / ECE | Unified Masked F1 (ECE) |
|---|---:|---:|---|---|
| T1 | 4 | 0.7227 | 0.4428 / 0.4398 / **0.4343** [0.3827, 0.4820] / 0.374/0.515/0.430 / 0.0423 | 0.3256 (0.1187) |
| T1b | 5 | 0.8226 | 0.5543 / 0.5744 / **0.5602** [0.5244, 0.5942] / 0.530/0.521/0.671 / 0.0446 | 0.3005 (0.2653) |
| T2a | 7 | 0.6613 | 0.7720 / 0.7662 / **0.7581** [0.7339, 0.7800] / 0.871/0.695/0.732 / 0.0274 | 0.7636 (0.0337) |
| T2b | 10 | 0.8632 | 0.7743 / 0.7716 / **0.7623** [0.7391, 0.7834] / 0.868/0.694/0.752 / 0.0151 | 0.7686 (0.0268) |
| T3 | 15 | 0.8977 | 0.7776 / 0.7730 / **0.7668** [0.7444, 0.7888] / 0.860/0.713/0.746 / 0.0218 | 0.7686 (0.0194) |
| T4 | 31 | 0.9094 | 0.7975 / 0.7945 / **0.7907** [0.7712, 0.8096] / 0.838/0.768/0.778 / 0.0214 | 0.7907 (0.0214) |

## APOE Contribution Test (`N=3,022`, `456` subjects)
| Contrast | Without APOE F1 | With APOE F1 | Delta Macro-F1 [95% CI] | $p_{\text{perm}}$ | $p_{\text{Holm}}$ (`staging`, $m=6$) |
|---|---:|---:|---|---:|---:|
| Staging: APOE in T1 (T1 vs T1_noAPOE) | 0.3746 | 0.4343 | +0.0598 [+0.0129, +0.1008] | 0.0102 | 0.0408 |
| Staging: APOE in T2b (T2b vs T2b_noAPOE) | 0.7617 | 0.7623 | +0.0005 [-0.0184, +0.0183] | 0.9561 | 0.9561 |

## Table 6 & 7 (Final): Model B Multi-Horizon Forecasting
| Target | Horizon | N Anchors (Subj.) | Test MAE [95% CI] | Persistence MAE | Slope MAE | $p_{\text{perm}}$ | $p_{\text{Holm}}$ (`forecasting`, $m=13$) |
|---|---:|---:|---:|---:|---:|---:|---:|
| MMSE | 6m | 755 (225) | 1.3546 [1.2376, 1.4750] | 1.4252 | 1.7807 | 0.0498 | 0.3984 |
| CDGLOBAL | 6m | 748 (225) | 0.0662 [0.0512, 0.0820] | 0.0608 | 0.0803 | 0.0566 | 0.3984 |
| TOTSCORE | 6m | 527 (225) | 2.7879 [2.5639, 3.0381] | 2.9280 | 3.9725 | 0.0546 | 0.3984 |
| MMSE | 12m | 1,135 (266) | 1.4702 [1.3553, 1.5848] | 1.6026 | 2.1077 | 0.0019 | 0.0209 |
| CDGLOBAL | 12m | 1,140 (271) | 0.1139 [0.0981, 0.1310] | 0.1118 | 0.1391 | 0.5420 | 1.0000 |
| TOTSCORE | 12m | 872 (265) | 2.9458 [2.7310, 3.1999] | 3.2236 | 4.8278 | 0.0001 | 0.0013 |
| MMSE | 24m | 880 (223) | 1.5561 [1.4021, 1.7175] | 1.7386 | 2.4077 | 0.0035 | 0.0350 |
| CDGLOBAL | 24m | 887 (233) | 0.1392 [0.1156, 0.1663] | 0.1522 | 0.1875 | 0.0377 | 0.3393 |
| TOTSCORE | 24m | 664 (220) | 3.1286 [2.8324, 3.4647] | 3.6651 | 6.2532 | 0.0001 | 0.0013 |

## Table 8 (Final): Conversion Endpoints
| Locked Role | Horizon | N (Ev., Subj.) | AUROC [95% CI] | PR-AUC | BSS | ECE | JT z ($p_{\text{inc}}$) |
|---|---:|---|---:|---:|---:|---:|---:|
| Primary: AD-only (MCI) | 6m | 527 (25, 134) | 0.7904 [0.7074, 0.8797] | 0.1620 | +0.0428 | 0.0212 | 3.55 (1.95e-04) |
| Secondary: AD-only (CN+MCI) | 6m | 864 (28, 195) | 0.8293 [0.7573, 0.8970] | 0.1504 | +0.0465 | 0.0127 | 3.92 (4.38e-05) |
| Supplementary: Diagnostic worsening (CN+MCI) | 6m | 864 (46, 195) | 0.6270 [0.5394, 0.7140] | 0.1282 | +0.0144 | 0.0106 | 1.97 (2.47e-02) |
| Primary: AD-only (MCI) | 12m | 707 (74, 165) | 0.8590 [0.8175, 0.9030] | 0.4301 | +0.1947 | 0.0195 | 8.44 (1.60e-17) |
| Secondary: AD-only (CN+MCI) | 12m | 1,239 (77, 277) | 0.8977 [0.8635, 0.9303] | 0.4093 | +0.2094 | 0.0102 | 8.56 (5.50e-18) |
| Supplementary: Diagnostic worsening (CN+MCI) | 12m | 1,239 (109, 277) | 0.7434 [0.6779, 0.8115] | 0.3419 | +0.1349 | 0.0178 | 6.60 (2.11e-11) |
| Primary: AD-only (MCI) | 24m | 523 (109, 130) | 0.8397 [0.7818, 0.8922] | 0.5798 | +0.2519 | 0.0311 | 10.07 (3.56e-24) |
| Secondary: AD-only (CN+MCI) | 24m | 937 (109, 217) | 0.9165 [0.8831, 0.9459] | 0.5745 | +0.3237 | 0.0224 | 11.88 (7.84e-33) |
| Supplementary: Diagnostic worsening (CN+MCI) | 24m | 937 (143, 217) | 0.8118 [0.7580, 0.8600] | 0.5008 | +0.2174 | 0.0141 | 10.48 (5.15e-26) |

## Table 10 (Four Holm Families): All `47` Paired Contrasts (`staging`=6, `forecasting`=13, `conversion`=18, `sequence`=10)
| Family ($m$) | Contrast | Metric | N (Subj.) | Delta [95% CI] | $p_{\text{perm}}$ | $p_{\text{Holm}}$ | Flag |
|---|---|---|---:|---|---:|---:|---|
| staging (6) | Staging: CSF (T3 vs T2b) [ABETA non-null] | Macro-F1 | 486 (178) | +0.0140 [-0.0014, +0.0314] | 0.0915 | 0.1830 | No |
| staging (6) | Staging: Isolated MRI (T2b+MRI vs T2b) [mri_obs==1] | Macro-F1 | 1,996 (344) | +0.0302 [+0.0113, +0.0506] | 0.0035 | 0.0175 | No |
| staging (6) | Staging: Multimodal (T4 vs T2b) [mri_obs==1] | Macro-F1 | 1,996 (344) | +0.0317 [+0.0122, +0.0522] | 0.0026 | 0.0156 | No |
| staging (6) | Staging: Complete CSF+MRI (T4 vs T2b) [ABETA & mri_obs==1] | Macro-F1 | 472 (177) | +0.0347 [+0.0067, +0.0642] | 0.0184 | 0.0552 | CI/Holm |
| staging (6) | Staging: APOE in T1 (T1 vs T1_noAPOE) | Macro-F1 | 3,022 (456) | +0.0598 [+0.0129, +0.1008] | 0.0102 | 0.0408 | No |
| staging (6) | Staging: APOE in T2b (T2b vs T2b_noAPOE) | Macro-F1 | 3,022 (456) | +0.0005 [-0.0184, +0.0183] | 0.9561 | 0.9561 | No |
| forecasting (13) | Forecast 12m MMSE: +MRI vs Base (all valid test anchors) | MAE | 1,135 (266) | -0.0217 [-0.0527, +0.0097] | 0.1950 | 0.9749 | No |
| forecasting (13) | Forecast 12m MMSE: +MRI vs Base (mri_obs==1 anchors only) | MAE | 978 (246) | -0.0233 [-0.0562, +0.0152] | 0.2304 | 0.9749 | No |
| forecasting (13) | Forecast 12m MMSE: +Vitals vs Base (all valid test anchors) | MAE | 1,135 (266) | +0.0051 [-0.0163, +0.0262] | 0.6466 | 1.0000 | No |
| forecasting (13) | Forecast 12m MMSE: +Vitals vs Base (vitals_obs==1 anchors only) | MAE | 1,127 (263) | +0.0049 [-0.0150, +0.0263] | 0.6478 | 1.0000 | No |
| forecasting (13) | MMSE@6m vs Persistence | delta_MAE | 755 (225) | -0.0706 [-0.1368, -0.0008] | 0.0498 | 0.3984 | CI/Holm |
| forecasting (13) | CDGLOBAL@6m vs Persistence | delta_MAE | 748 (225) | +0.0054 [+0.0001, +0.0111] | 0.0566 | 0.3984 | CI/p |
| forecasting (13) | TOTSCORE@6m vs Persistence | delta_MAE | 527 (225) | -0.1400 [-0.2720, +0.0031] | 0.0546 | 0.3984 | No |
| forecasting (13) | MMSE@12m vs Persistence | delta_MAE | 1,135 (266) | -0.1324 [-0.2184, -0.0483] | 0.0019 | 0.0209 | No |
| forecasting (13) | CDGLOBAL@12m vs Persistence | delta_MAE | 1,140 (271) | +0.0021 [-0.0048, +0.0085] | 0.5420 | 1.0000 | No |
| forecasting (13) | TOTSCORE@12m vs Persistence | delta_MAE | 872 (265) | -0.2778 [-0.4260, -0.1397] | 0.0001 | 0.0013 | No |
| forecasting (13) | MMSE@24m vs Persistence | delta_MAE | 880 (223) | -0.1826 [-0.3039, -0.0645] | 0.0035 | 0.0350 | No |
| forecasting (13) | CDGLOBAL@24m vs Persistence | delta_MAE | 887 (233) | -0.0130 [-0.0252, -0.0008] | 0.0377 | 0.3393 | CI/Holm |
| forecasting (13) | TOTSCORE@24m vs Persistence | delta_MAE | 664 (220) | -0.5366 [-0.7783, -0.3015] | 0.0001 | 0.0013 | No |
| conversion (18) | Primary: AD-only (MCI) @6m vs Stage+MMSE_LogReg | delta_AUROC | 527 (134) | +0.0961 [+0.0063, +0.1989] | 0.0306 | 0.0918 | CI/Holm |
| conversion (18) | Primary: AD-only (MCI) @6m vs Stage_only_LogReg | delta_AUROC | 527 (134) | +0.2904 [+0.2074, +0.3797] | 0.0001 | 0.0018 | No |
| conversion (18) | Primary: AD-only (MCI) @12m vs Stage+MMSE_LogReg | delta_AUROC | 707 (165) | +0.1053 [+0.0464, +0.1717] | 0.0001 | 0.0018 | No |
| conversion (18) | Primary: AD-only (MCI) @12m vs Stage_only_LogReg | delta_AUROC | 707 (165) | +0.3590 [+0.3175, +0.4030] | 0.0001 | 0.0018 | No |
| conversion (18) | Primary: AD-only (MCI) @24m vs Stage+MMSE_LogReg | delta_AUROC | 523 (130) | +0.0898 [+0.0293, +0.1481] | 0.0019 | 0.0114 | No |
| conversion (18) | Primary: AD-only (MCI) @24m vs Stage_only_LogReg | delta_AUROC | 523 (130) | +0.3397 [+0.2818, +0.3922] | 0.0001 | 0.0018 | No |
| conversion (18) | Secondary: AD-only (CN+MCI) @6m vs Stage+MMSE_LogReg | delta_AUROC | 864 (195) | +0.0822 [+0.0267, +0.1461] | 0.0085 | 0.0340 | No |
| conversion (18) | Secondary: AD-only (CN+MCI) @6m vs Stage_only_LogReg | delta_AUROC | 864 (195) | +0.1831 [+0.1226, +0.2396] | 0.0001 | 0.0018 | No |
| conversion (18) | Secondary: AD-only (CN+MCI) @12m vs Stage+MMSE_LogReg | delta_AUROC | 1,239 (277) | +0.0583 [+0.0262, +0.0940] | 0.0006 | 0.0042 | No |
| conversion (18) | Secondary: AD-only (CN+MCI) @12m vs Stage_only_LogReg | delta_AUROC | 1,239 (277) | +0.1896 [+0.1548, +0.2209] | 0.0001 | 0.0018 | No |
| conversion (18) | Secondary: AD-only (CN+MCI) @24m vs Stage+MMSE_LogReg | delta_AUROC | 937 (217) | +0.0416 [+0.0104, +0.0697] | 0.0048 | 0.0240 | No |
| conversion (18) | Secondary: AD-only (CN+MCI) @24m vs Stage_only_LogReg | delta_AUROC | 937 (217) | +0.1665 [+0.1281, +0.2042] | 0.0001 | 0.0018 | No |
| conversion (18) | Supplementary: Any worsening (CN+MCI) @6m vs Stage+MMSE_LogReg | delta_AUROC | 864 (195) | -0.0266 [-0.1072, +0.0585] | 0.5144 | 0.5144 | No |
| conversion (18) | Supplementary: Any worsening (CN+MCI) @6m vs Stage_only_LogReg | delta_AUROC | 864 (195) | +0.1621 [+0.1051, +0.2172] | 0.0001 | 0.0018 | No |
| conversion (18) | Supplementary: Any worsening (CN+MCI) @12m vs Stage+MMSE_LogReg | delta_AUROC | 1,239 (277) | +0.0421 [-0.0118, +0.0960] | 0.1385 | 0.2770 | No |
| conversion (18) | Supplementary: Any worsening (CN+MCI) @12m vs Stage_only_LogReg | delta_AUROC | 1,239 (277) | +0.1840 [+0.1446, +0.2216] | 0.0001 | 0.0018 | No |
| conversion (18) | Supplementary: Any worsening (CN+MCI) @24m vs Stage+MMSE_LogReg | delta_AUROC | 937 (217) | +0.0827 [+0.0417, +0.1243] | 0.0001 | 0.0018 | No |
| conversion (18) | Supplementary: Any worsening (CN+MCI) @24m vs Stage_only_LogReg | delta_AUROC | 937 (217) | +0.1914 [+0.1470, +0.2388] | 0.0001 | 0.0018 | No |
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
