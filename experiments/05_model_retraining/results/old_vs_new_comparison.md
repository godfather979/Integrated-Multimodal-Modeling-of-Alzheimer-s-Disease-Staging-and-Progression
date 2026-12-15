# Internal Audit: OLD (`E00b/E00c` corrupted APOE) vs NEW (`E00e` fixed APOE)

| Section | Item | Metric | Old Value [95% CI] | New Value [95% CI] | Delta (New - Old) | CI Width | Moved > CI Width? | Outside Old CI? |
|---|---|---|---|---|---:|---:|---|---|
| Staging_TierSpecific | T1 | Macro-F1 | 0.3765 [0.3325, 0.4203] | 0.4625 [0.4172, 0.5054] | +0.0860 | 0.0878 | No | YES |
| Staging_TierSpecific | T1b | Macro-F1 | 0.5692 [0.5354, 0.6039] | 0.5759 [0.5425, 0.6101] | +0.0067 | 0.0685 | No | No |
| Staging_TierSpecific | T2a | Macro-F1 | 0.7484 [0.7265, 0.7713] | 0.7611 [0.7369, 0.7832] | +0.0127 | 0.0448 | No | No |
| Staging_TierSpecific | T2b | Macro-F1 | 0.7660 [0.7451, 0.7881] | 0.7717 [0.7492, 0.7920] | +0.0057 | 0.0430 | No | No |
| Staging_TierSpecific | T3 | Macro-F1 | 0.7704 [0.7502, 0.7933] | 0.7754 [0.7532, 0.7952] | +0.0050 | 0.0431 | No | No |
| Staging_TierSpecific | T4 | Macro-F1 | 0.7725 [0.7526, 0.7930] | 0.7872 [0.7677, 0.8058] | +0.0147 | 0.0404 | No | No |
| Forecasting_ModelB | MMSE@6m | MAE | 1.3847 [1.2613, 1.5128] | 1.3699 [1.2469, 1.4979] | -0.0148 | 0.2515 | No | No |
| Forecasting_ModelB | CDGLOBAL@6m | MAE | 0.0642 [0.0490, 0.0800] | 0.0639 [0.0488, 0.0797] | -0.0003 | 0.0310 | No | No |
| Forecasting_ModelB | TOTSCORE@6m | MAE | 2.8408 [2.6089, 3.0748] | 2.8003 [2.5653, 3.0440] | -0.0405 | 0.4659 | No | No |
| Forecasting_ModelB | MMSE@12m | MAE | 1.4652 [1.3535, 1.5806] | 1.4667 [1.3499, 1.5851] | +0.0015 | 0.2271 | No | No |
| Forecasting_ModelB | CDGLOBAL@12m | MAE | 0.1133 [0.0972, 0.1297] | 0.1129 [0.0971, 0.1299] | -0.0004 | 0.0325 | No | No |
| Forecasting_ModelB | TOTSCORE@12m | MAE | 2.9025 [2.6908, 3.1494] | 2.9270 [2.7129, 3.1762] | +0.0245 | 0.4586 | No | No |
| Forecasting_ModelB | MMSE@24m | MAE | 1.5603 [1.4028, 1.7252] | 1.5525 [1.3982, 1.7120] | -0.0078 | 0.3224 | No | No |
| Forecasting_ModelB | CDGLOBAL@24m | MAE | 0.1385 [0.1152, 0.1652] | 0.1386 [0.1151, 0.1653] | +0.0001 | 0.0500 | No | No |
| Forecasting_ModelB | TOTSCORE@24m | MAE | 3.1195 [2.8243, 3.4406] | 3.0713 [2.7955, 3.3774] | -0.0482 | 0.6163 | No | No |
| Conversion | iii_AD_only_MCI_only@6m | AUROC | 0.7826 [0.6931, 0.8752] | 0.7810 [0.6909, 0.8697] | -0.0016 | 0.1821 | No | No |
| Conversion | ii_AD_only_CN_MCI@6m | AUROC | 0.8041 [0.7131, 0.8899] | 0.8304 [0.7597, 0.9016] | +0.0263 | 0.1768 | No | No |
| Conversion | i_any_worsening_CN_MCI@6m | AUROC | 0.6239 [0.5357, 0.7087] | 0.6147 [0.5215, 0.7071] | -0.0092 | 0.1730 | No | No |
| Conversion | iii_AD_only_MCI_only@12m | AUROC | 0.8503 [0.8056, 0.8947] | 0.8549 [0.8099, 0.8985] | +0.0046 | 0.0891 | No | No |
| Conversion | ii_AD_only_CN_MCI@12m | AUROC | 0.8906 [0.8569, 0.9241] | 0.8994 [0.8664, 0.9312] | +0.0088 | 0.0672 | No | No |
| Conversion | i_any_worsening_CN_MCI@12m | AUROC | 0.7615 [0.7031, 0.8188] | 0.7619 [0.7025, 0.8237] | +0.0004 | 0.1157 | No | No |
| Conversion | iii_AD_only_MCI_only@24m | AUROC | 0.8299 [0.7752, 0.8852] | 0.8448 [0.7881, 0.8945] | +0.0149 | 0.1100 | No | No |
| Conversion | ii_AD_only_CN_MCI@24m | AUROC | 0.9110 [0.8754, 0.9416] | 0.9173 [0.8842, 0.9463] | +0.0063 | 0.0662 | No | No |
| Conversion | i_any_worsening_CN_MCI@24m | AUROC | 0.8111 [0.7564, 0.8611] | 0.8103 [0.7549, 0.8607] | -0.0008 | 0.1047 | No | No |
