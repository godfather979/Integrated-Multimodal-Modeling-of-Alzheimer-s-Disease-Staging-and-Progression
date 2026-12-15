# Part A — Conversion Label Audit (`E00b_closeout`)

## A.1 Exact Code Defining `converted` and Clinical Meaning

Source: `server\experiments\exp10_progression.py`, lines 193–196 (`build_progression_anchors`, horizon matching within $\pm 3$ months) and lines 537–538 (non-demented anchor filter):

```python
# lines 193-196:
anchor_dx = int(anchor["DIAGNOSIS"])
future_dx = int(future["DIAGNOSIS"])
converted = int(future_dx > anchor_dx)
reversion = int(future_dx < anchor_dx)

# lines 537-538:
train_notad = anc_train[anc_train["anchor_dx"] < 3].dropna(subset=["anchor_dx", "anchor_MMSE"])
test_notad  = anc_test[anc_test["anchor_dx"] < 3].dropna(subset=["anchor_dx", "anchor_MMSE", "converted"])
```

Where ADNI `DIAGNOSIS` is encoded as `1 = CN`, `2 = MCI`, `3 = AD`:

- **Does `CN -> MCI` count as conversion?** **YES.** Because `anchor_dx < 3` includes both `CN (1)` and `MCI (2)` anchors and `converted = int(future_dx > anchor_dx)`, **any diagnostic worsening counts as `converted = 1`**:
  - `CN (1) -> MCI (2)` (`2 > 1`) $\rightarrow$ `converted = 1`
  - `CN (1) -> AD (3)` (`3 > 1`) $\rightarrow$ `converted = 1`
  - `MCI (2) -> AD (3)` (`3 > 2`) $\rightarrow$ `converted = 1`
- The frozen E00 conversion endpoint is therefore **composite clinical worsening (`any_worsening`) among non-demented anchors (`CN` or `MCI`)**, NOT exclusively incident AD dementia (`AD-only`).

---

## A.2 Identical Held-Out Test Comparison Across Three Conversion Definitions

For `(ii) AD_only_CN_MCI` and `(iii) AD_only_MCI_only`, CatBoost models were trained cleanly on `anc_train` with identical `train_gbm_conversion` hyperparameters (`iterations=500, depth=5, learning_rate=0.05, auto_class_weights="Balanced", seed=42`, early stopping `50` on `anc_val`; zero test tuning) and evaluated on the identical eligible test anchors (`anc_test[anchor_dx < 3]` with non-missing `anchor_dx` and `anchor_MMSE` for `(i)` and `(ii)`, and its strict `anchor_dx == 2` subset for `(iii)`):

| Horizon | Definition | $N$ anchors | Events ($\%$) | $N$ subj | AUROC $[95\%\ \text{CI}]$ | PR-AUC | Brier | BSS | ECE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **6m** | (i) Any worsening (`CN+MCI`, frozen) | 864 | 46 (5.32%) | 195 | 0.6239 [0.5357, 0.7087] | 0.1158 | 0.0500 | 0.0089 | 0.0111 |
| **6m** | (ii) AD-only (`CN+MCI` anchors) | 864 | 28 (3.24%) | 195 | 0.8041 [0.7131, 0.8899] | 0.1597 | 0.0296 | 0.0575 | 0.0106 |
| **6m** | (iii) AD-only (`MCI` anchors only) | 527 | 25 (4.74%) | 134 | 0.7826 [0.6931, 0.8752] | 0.1490 | 0.0442 | 0.0216 | 0.0178 |
| **12m** | (i) Any worsening (`CN+MCI`, frozen) | 1,239 | 109 (8.80%) | 277 | 0.7615 [0.7031, 0.8188] | 0.3576 | 0.0692 | 0.1379 | 0.0198 |
| **12m** | (ii) AD-only (`CN+MCI` anchors) | 1,239 | 77 (6.21%) | 277 | 0.8906 [0.8569, 0.9241] | 0.4290 | 0.0455 | 0.2187 | 0.0100 |
| **12m** | (iii) AD-only (`MCI` anchors only) | 707 | 74 (10.47%) | 165 | 0.8503 [0.8056, 0.8947] | 0.4548 | 0.0746 | 0.2036 | 0.0258 |
| **24m** | (i) Any worsening (`CN+MCI`, frozen) | 937 | 143 (15.26%) | 217 | 0.8111 [0.7564, 0.8611] | 0.5112 | 0.1023 | 0.2088 | 0.0221 |
| **24m** | (ii) AD-only (`CN+MCI` anchors) | 937 | 109 (11.63%) | 217 | 0.9110 [0.8754, 0.9416] | 0.5885 | 0.0709 | 0.3104 | 0.0214 |
| **24m** | (iii) AD-only (`MCI` anchors only) | 523 | 109 (20.84%) | 130 | 0.8299 [0.7752, 0.8852] | 0.5952 | 0.1248 | 0.2434 | 0.0455 |

*(Key insight: Restricting the target from `any_worsening` to `AD-only` removes noisy short-horizon `CN -> MCI` transitions that have lower baseline separation, raising AUROC from `0.6239 / 0.7615 / 0.8111` to `0.8041 / 0.8906 / 0.9110` on the same `CN+MCI` anchors, and `0.7826 / 0.8503 / 0.8299` on standard `MCI -> AD` anchors.)*

---

## A.3 Quintile Audit, Ties, Trend Tests, and Explanation of 12m `Q2 > Q3` Non-Monotonicity

### Ties & Quintile Binning Rule
Quintiles are formed with `pd.qcut(prob.rank(method="first"), 5, labels=["Q1","Q2","Q3","Q4","Q5"])`. Because tree-based predictions are piecewise-constant across leaves and short-horizon probabilities concentrate in sparse clinical regimes, tied predictions occur:
- **6m:** `799/864` unique values (`7.52%` ties) for `(i)`, `746/864` (`13.66%` ties) for `(ii)`, `513/527` (`2.66%` ties) for `(iii)`.
- **12m:** `1,135/1,239` unique values (`8.39%` ties) for `(i)`, `1,180/1,239` (`4.76%` ties) for `(ii)`, `693/707` (`1.98%` ties) for `(iii)`.
- **24m:** `926/937` unique values (`1.17%` ties) for `(i)`, `920/937` (`1.81%` ties) for `(ii)`, `521/523` (`0.38%` ties) for `(iii)`.

Using `rank(method="first")` guarantees equal-sized bins (`±1` anchor) even when ties straddle a boundary, deterministically breaking ties by row index rather than dropping bin edges (which caused `pred_range` boundary overlap at `0.0506`, `0.0571` in `(i)` 12m). Jonckheere–Terpstra trend tests (`jt_J`, `jt_z`, `jt_p_two`, `jt_p_inc`) explicitly incorporate tie-corrected variance over the binary outcome vector across ordered quintiles `Q1 < ... < Q5`, while Spearman rank correlation is reported both on quintile bin index (`spearman_quintile_rho`) and unbinned predicted probability (`spearman_raw_rho`).

### Quintile Rates & Trend Tests Summary

| Horizon | Definition | Quintile Rates `Q1 -> Q2 -> Q3 -> Q4 -> Q5` (%) | Spearman $\rho$ (quintile / raw) | JT $z$ (one-sided $p$) |
|---|---|---|---:|---:|
| 6m | (i) Any worsening | `2.89 -> 5.20 -> 4.07 -> 4.62 -> 9.83` | `0.0838` (`p=0.0137`) / `0.0963` | `z=1.8843` (`p=0.0298`) |
| 6m | (ii) AD-only CN+MCI | `0.58 -> 1.16 -> 1.16 -> 2.31 -> 10.98` | `0.1756` (`p=2.07e-07`) / `0.1866` | `z=3.4664` (`p=2.64e-04`) |
| 6m | (iii) AD-only MCI | `0.94 -> 0.95 -> 1.90 -> 6.67 -> 13.21` | `0.2016` (`p=3.08e-06`) / `0.2081` | `z=3.4384` (`p=2.93e-04`) |
| 12m | (i) Any worsening | `2.42 -> 5.24 -> 2.83 -> 8.87 -> 24.60` | `0.2397` (`p=1.19e-17`) / `0.2566` | `z=7.1354` (`p=4.83e-13`) |
| 12m | (ii) AD-only CN+MCI | `0.40 -> 0.81 -> 0.00 -> 5.65 -> 24.19` | `0.3072` (`p=1.72e-28`) / `0.3266` | `z=8.5629` (`p=5.50e-18`) |
| 12m | (iii) AD-only MCI | `0.00 -> 0.71 -> 4.96 -> 15.60 -> 30.99` | `0.3556` (`p=1.67e-22`) / `0.3715` | `z=8.2129` (`p=1.08e-16`) |
| 24m | (i) Any worsening | `1.60 -> 4.28 -> 11.23 -> 16.58 -> 42.55` | `0.3711` (`p=5.83e-32`) / `0.3876` | `z=10.3660` (`p=1.77e-25`) |
| 24m | (ii) AD-only CN+MCI | `0.00 -> 0.53 -> 0.53 -> 14.97 -> 42.02` | `0.4350` (`p=1.53e-44`) / `0.4564` | `z=11.7490` (`p=3.57e-32`) |
| 24m | (iii) AD-only MCI | `0.95 -> 5.77 -> 13.33 -> 29.81 -> 54.29` | `0.4556` (`p=3.64e-28`) / `0.4642` | `z=9.7892` (`p=6.26e-23`) |

### Exact Explanation of 12-Month `Q2 (5.24%) > Q3 (2.83%)` Non-Monotonicity

From `conversion_label_quintiles.csv` (lines 17–21) for `12m`, `(i) i_any_worsening_CN_MCI` (`N=1,239`, `109` events):

| Quintile | Pred Prob Range | $N$ | Events (Rate) | Mean Pred | CN anchors (`events`) | MCI anchors (`events`) |
|---|---|---:|---:|---:|---:|---:|
| **Q1** | `[0.0277, 0.0506]` | 248 | 6 (`2.42%`) | `0.0437` | 204 (`6` CN$\rightarrow$MCI/AD) | 44 (`0`) |
| **Q2** | `[0.0506, 0.0571]` | 248 | 13 (`5.24%`) | `0.0539` | 157 (`13` CN$\rightarrow$MCI/AD) | 91 (`0`) |
| **Q3** | `[0.0571, 0.0699]` | 247 | 7 (`2.83%`) | `0.0618` | 113 (`7` CN$\rightarrow$MCI/AD) | 134 (`0`) |
| **Q4** | `[0.0700, 0.1243]` | 248 | 22 (`8.87%`) | `0.0911` | 55 (`7`) | 193 (`15`) |
| **Q5** | `[0.1252, 0.7168]` | 248 | 61 (`24.60%`) | `0.2629` | 3 (`2`) | 245 (`59`) |

**Root cause:**
1. **Zero MCI-to-AD events in Q1–Q3:** Every single event in Q1 (`6`), Q2 (`13`), and Q3 (`7`) — all `26` events across the lower three quintiles (`743` anchors) — is a **`CN` worsening event (`ev_MCI = 0` in Q1, Q2, Q3)**.
2. **Shifting `CN` vs `MCI` mixture across Q2 $\rightarrow$ Q3:** From Q2 to Q3, the proportion of `CN` anchors drops from `157/248` (`63.3%`) to `113/247` (`45.7%`), while stable low-risk `MCI` anchors rise from `91/248` (`36.7%`) to `134/247` (`54.3%`). Because those low-risk `MCI` anchors happen to have `0/134` 12-month conversions while `CN` anchors experience modest `CN -> MCI` fluctuation (`13/157 = 8.28%` in Q2 vs `7/113 = 6.19%` in Q3), mixing the two distinct transition hazards (`CN->MCI` vs `MCI->AD`) into a single composite risk score causes Q2's observed rate (`13/248 = 5.24%`) to exceed Q3's (`7/247 = 2.83%`), even though predicted probabilities remain tightly clustered (`0.0539` vs `0.0618`).
3. **Elimination under standard MCI-only task:** When evaluated cleanly on `MCI`-only anchors (`(iii) iii_AD_only_MCI_only`), 12-month quintiles are **strictly monotonic**: `0.00% (0/142) -> 0.71% (1/141) -> 4.96% (7/141) -> 15.60% (22/141) -> 30.99% (44/142)`.

---

## A.4 Paired Cluster-Bootstrap $\Delta\text{AUROC}$ vs Simple Baselines (`B=1000`, `P=10,000` Permutations)

| Horizon | Definition | Model AUROC | vs `Stage+MMSE` LogReg (`Base -> Δ [CI], p`) | vs `Stage-only` LogReg (`Base -> Δ [CI], p`) |
|---|---|---:|---|---|
| **6m** | (i) Any worsening (`N=864`) | 0.6239 | `0.6536 -> -0.0297 [-0.1083, +0.0490], p=0.4310` | `0.4649 -> +0.1590 [+0.0941, +0.2155], p=0.0001` |
| **6m** | (ii) AD-only CN+MCI (`N=864`) | 0.8041 | `0.7471 -> +0.0571 [+0.0062, +0.1183], p=0.0430` | `0.6462 -> +0.1579 [+0.0848, +0.2229], p=0.0007` |
| **6m** | (iii) AD-only MCI (`N=527`) | 0.7826 | `0.6943 -> +0.0883 [+0.0139, +0.1815], p=0.0164` | `0.5000 -> +0.2826 [+0.1931, +0.3752], p=0.0001` |
| **12m** | (i) Any worsening (`N=1239`) | 0.7615 | `0.7013 -> +0.0602 [+0.0101, +0.1124], p=0.0200` | `0.5594 -> +0.2022 [+0.1632, +0.2395], p=0.0001` |
| **12m** | (ii) AD-only CN+MCI (`N=1239`) | 0.8906 | `0.8394 -> +0.0511 [+0.0208, +0.0837], p=0.0020` | `0.7081 -> +0.1824 [+0.1485, +0.2147], p=0.0001` |
| **12m** | (iii) AD-only MCI (`N=707`) | 0.8503 | `0.7537 -> +0.0966 [+0.0397, +0.1541], p=0.0002` | `0.5000 -> +0.3503 [+0.3056, +0.3947], p=0.0001` |
| **24m** | (i) Any worsening (`N=937`) | 0.8111 | `0.7291 -> +0.0821 [+0.0407, +0.1224], p=0.0002` | `0.6204 -> +0.1907 [+0.1436, +0.2409], p=0.0001` |
| **24m** | (ii) AD-only CN+MCI (`N=937`) | 0.9110 | `0.8749 -> +0.0361 [+0.0045, +0.0649], p=0.0165` | `0.7500 -> +0.1610 [+0.1229, +0.2004], p=0.0001` |
| **24m** | (iii) AD-only MCI (`N=523`) | 0.8299 | `0.7498 -> +0.0801 [+0.0223, +0.1355], p=0.0048` | `0.5000 -> +0.3299 [+0.2752, +0.3852], p=0.0001` |

*(Note: Under the composite `any_worsening` label at 6 months, the model does NOT beat `Stage+MMSE` logistic regression (`Δ = -0.0297, p=0.4310`), whereas for both AD-only definitions `(ii)` and `(iii)` it significantly outperforms both `Stage+MMSE` and `Stage-only` across all three horizons `6m`, `12m`, and `24m`.)*
