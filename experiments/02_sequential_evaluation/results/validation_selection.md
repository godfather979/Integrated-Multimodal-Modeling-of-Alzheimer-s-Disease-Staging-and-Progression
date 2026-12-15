# Part B — Validation-Only Model Selection Table (`E00b_closeout`)

Evaluated **strictly on the held-out ADNI validation split (`VAL_ONLY`)** with patient-cluster bootstrap 95% confidence intervals (`B=1,000`, `seed=42`). **No test-split metrics were computed or inspected for non-frozen `v2` candidates.**

| Task / Target | Split | $N$ units ($N$ subj) | Candidate A (E00 Frozen) | Val Metric A $[95\%\ \text{CI}]$ (Aux) | Candidate B (Non-frozen `v2`) | Val Metric B $[95\%\ \text{CI}]$ (Aux) | Persistence Val MAE | Better on Validation |
|---|---|---:|---|---|---|---|---:|---|
| **Staging T2b** | `VAL_ONLY` | 3,162 (455) | `stager_model` (E00 thesis, 31 feat, T2b masked) | **Macro-F1 = 0.7586** [0.7369, 0.7799]<br>*(Acc=0.7770, BalAcc=0.7441, ECE=0.0204)* | `stager_model_v2` (HISS v2, 17 feat, T2b masked) | Macro-F1 = 0.7429 [0.7216, 0.7635]<br>*(Acc=0.7612, BalAcc=0.7504, ECE=0.0351)* | — | **`stager_model` (+0.0157 F1, lower ECE)** |
| **Staging T4** | `VAL_ONLY` | 3,162 (455) | `stager_model` (E00 thesis, 31 feat) | Macro-F1 = 0.7638 [0.7444, 0.7836]<br>*(Acc=0.7758, BalAcc=0.7622, ECE=0.0218)* | `stager_model_v2` (HISS v2, 17 feat) | **Macro-F1 = 0.7652** [0.7424, 0.7847]<br>*(Acc=0.7802, BalAcc=0.7755, ECE=0.0229)* | — | Marginal (`stager_model_v2` +0.0014 F1, CIs nearly identical) |
| **Forecast MMSE 6m** | `VAL_ONLY` | 785 (248) | `exp10` level CatBoost (`progression_gbm_MMSE_6m`) | MAE = 1.5360 [1.3744, 1.6963] | `v2` delta CatBoost (`progression_gbm_delta_MMSE_6m`) | **MAE = 1.5169** [1.3790, 1.6514] | 1.6828 | `v2` delta (`-0.0191` MAE) |
| **Forecast MMSE 12m** | `VAL_ONLY` | 1,177 (283) | `exp10` level CatBoost (`progression_gbm_MMSE_12m`) | **MAE = 1.5492** [1.4067, 1.6990] | `v2` delta CatBoost (`progression_gbm_delta_MMSE_12m`) | MAE = 1.5707 [1.4417, 1.7069] | 1.7298 | **`exp10` level (`-0.0215` MAE)** |
| **Forecast MMSE 24m** | `VAL_ONLY` | 918 (249) | `exp10` level CatBoost (`progression_gbm_MMSE_24m`) | **MAE = 1.7051** [1.5100, 1.9274] | `v2` delta CatBoost (`progression_gbm_delta_MMSE_24m`) | MAE = 1.7448 [1.5516, 1.9546] | 1.9662 | **`exp10` level (`-0.0397` MAE)** |

## Decision Notes for Author Review
1. **Staging (`stager_model` vs `stager_model_v2`):** `stager_model` (E00 frozen, 31 features) wins clearly on incomplete tier **T2b** (`0.7586` vs `0.7429` Macro-F1; ECE `0.0204` vs `0.0351`) and is statistically tied on **T4** (`0.7638` vs `0.7652`). *(Also note Part C shows dedicated tier-specific models solve the `T1`/`T1b` unified-masking collapse.)*
2. **MMSE Forecasting (`exp10` level vs `v2` delta):** `exp10` level CatBoost beats `v2` delta CatBoost on **12m** (`1.5492` vs `1.5707`) and **24m** (`1.7051` vs `1.7448`), while `v2` delta is marginally lower at **6m** (`1.5169` vs `1.5360`). Both outperform persistence (`1.6828 / 1.7298 / 1.9662`) across all horizons on validation.
3. **Recommendation:** Keep E00 frozen models (`stager_model` + `exp10` level CatBoost) as the primary family unless you explicitly decide to swap a single horizon/variant based strictly on this validation table.
