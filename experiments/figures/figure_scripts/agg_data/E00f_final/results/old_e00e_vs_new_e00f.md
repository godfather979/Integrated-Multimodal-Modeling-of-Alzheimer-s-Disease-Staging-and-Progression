# Internal Audit: OLD (`E00e` fixed APOE) vs NEW (`E00f` fixed `_demog` + MRI ICV + `T4` cols)

| Section | Item | Metric | E00e Value [95% CI] | E00f Value [95% CI] | Delta (E00f - E00e) | E00e CI Width | Moved > CI Width? | Outside Old CI? |
|---|---|---|---|---|---:|---:|---|---|
| Staging_TierSpecific | T1 | Macro-F1 | 0.4625 [0.4172, 0.5054] | 0.4343 [0.3827, 0.4820] | -0.0282 | 0.0882 | No | No |
| Staging_TierSpecific | T1b | Macro-F1 | 0.5759 [0.5425, 0.6101] | 0.5602 [0.5244, 0.5942] | -0.0157 | 0.0676 | No | No |
| Staging_TierSpecific | T2a | Macro-F1 | 0.7611 [0.7369, 0.7832] | 0.7581 [0.7339, 0.7800] | -0.0030 | 0.0463 | No | No |
| Staging_TierSpecific | T2b | Macro-F1 | 0.7717 [0.7492, 0.7920] | 0.7623 [0.7391, 0.7834] | -0.0094 | 0.0428 | No | No |
| Staging_TierSpecific | T3 | Macro-F1 | 0.7754 [0.7532, 0.7952] | 0.7668 [0.7444, 0.7888] | -0.0086 | 0.0420 | No | No |
| Staging_TierSpecific | T4 | Macro-F1 | 0.7872 [0.7677, 0.8058] | 0.7907 [0.7712, 0.8096] | +0.0035 | 0.0381 | No | No |
| Forecasting_ModelB | MMSE@6m | MAE | 1.3699 [1.2469, 1.4979] | 1.3546 [1.2376, 1.4750] | -0.0153 | 0.2510 | No | No |
| Forecasting_ModelB | CDGLOBAL@6m | MAE | 0.0639 [0.0488, 0.0797] | 0.0662 [0.0512, 0.0820] | +0.0023 | 0.0309 | No | No |
| Forecasting_ModelB | TOTSCORE@6m | MAE | 2.8003 [2.5653, 3.0440] | 2.7879 [2.5639, 3.0381] | -0.0124 | 0.4787 | No | No |
| Forecasting_ModelB | MMSE@12m | MAE | 1.4667 [1.3499, 1.5851] | 1.4702 [1.3553, 1.5848] | +0.0035 | 0.2352 | No | No |
| Forecasting_ModelB | CDGLOBAL@12m | MAE | 0.1129 [0.0971, 0.1299] | 0.1139 [0.0981, 0.1310] | +0.0010 | 0.0328 | No | No |
| Forecasting_ModelB | TOTSCORE@12m | MAE | 2.9270 [2.7129, 3.1762] | 2.9458 [2.7310, 3.1999] | +0.0188 | 0.4633 | No | No |
| Forecasting_ModelB | MMSE@24m | MAE | 1.5525 [1.3982, 1.7120] | 1.5561 [1.4021, 1.7175] | +0.0036 | 0.3138 | No | No |
| Forecasting_ModelB | CDGLOBAL@24m | MAE | 0.1386 [0.1151, 0.1653] | 0.1392 [0.1156, 0.1663] | +0.0006 | 0.0502 | No | No |
| Forecasting_ModelB | TOTSCORE@24m | MAE | 3.0713 [2.7955, 3.3774] | 3.1286 [2.8324, 3.4647] | +0.0573 | 0.5819 | No | No |
| Conversion | iii_AD_only_MCI_only@6m | AUROC | 0.7810 [0.6909, 0.8697] | 0.7904 [0.7074, 0.8797] | +0.0094 | 0.1788 | No | No |
| Conversion | ii_AD_only_CN_MCI@6m | AUROC | 0.8304 [0.7597, 0.9016] | 0.8293 [0.7573, 0.8970] | -0.0011 | 0.1419 | No | No |
| Conversion | i_any_worsening_CN_MCI@6m | AUROC | 0.6147 [0.5215, 0.7071] | 0.6270 [0.5394, 0.7140] | +0.0123 | 0.1856 | No | No |
| Conversion | iii_AD_only_MCI_only@12m | AUROC | 0.8549 [0.8099, 0.8985] | 0.8590 [0.8175, 0.9030] | +0.0041 | 0.0886 | No | No |
| Conversion | ii_AD_only_CN_MCI@12m | AUROC | 0.8994 [0.8664, 0.9312] | 0.8977 [0.8635, 0.9303] | -0.0017 | 0.0648 | No | No |
| Conversion | i_any_worsening_CN_MCI@12m | AUROC | 0.7619 [0.7025, 0.8237] | 0.7434 [0.6779, 0.8115] | -0.0185 | 0.1212 | No | No |
| Conversion | iii_AD_only_MCI_only@24m | AUROC | 0.8448 [0.7881, 0.8945] | 0.8397 [0.7818, 0.8922] | -0.0051 | 0.1064 | No | No |
| Conversion | ii_AD_only_CN_MCI@24m | AUROC | 0.9173 [0.8842, 0.9463] | 0.9165 [0.8831, 0.9459] | -0.0008 | 0.0621 | No | No |
| Conversion | i_any_worsening_CN_MCI@24m | AUROC | 0.8103 [0.7549, 0.8607] | 0.8118 [0.7580, 0.8600] | +0.0015 | 0.1058 | No | No |
