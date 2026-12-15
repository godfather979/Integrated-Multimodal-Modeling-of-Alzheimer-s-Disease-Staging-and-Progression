# CHECK.md — `E00c_lock` Provenance Verification, Decision Lock & Multiplicity Report

## 1. What Was Run
- **Script:** `D:\family\MiniProject\Allele Prediction\NetMAHIB_Paper\experiments\E00c_lock\run.py`
  - **SHA-256:** `7f6934d653505844ff150cf14f28c1cb0e29ada207224b345156f69ee802e7a2`
  - Executed cleanly (`exit 0`, `4.95 s`), using frozen `split_manifest.csv` (`SHA-256 = e83576e288b0785e658462ac85f4378ef35891799e8ab213e3b61edd4fc0ff2c`, `seed=42`, `B=1,000`, `P=10,000`).
- **Deliverables Generated (`E00c_lock\` + updated `E00b_closeout\` SSOT):**
  - `DECISIONS.md` (locked choices a–e, including explicit unsoftened AD-only chronology)
  - `results\tier_specific_provenance.csv`
  - `results\table_staging_tier_specific.csv` & `latex\table_staging_tier_specific.tex`
  - `results\table_forecasting.csv` & `latex\table_forecasting.tex`
  - `results\table_conversion.csv` & `latex\table_conversion.tex`
  - `results\table_paired_contrasts.csv` & `latex\table_paired_contrasts.tex`
  - `results\table_sequences.csv` & `latex\table_sequences.tex`
  - Updated `experiments\E00b_closeout\results\numbers_final.json` and `numbers_final.md`
- **Safety Check:** Zero files inside `paper\` were modified.

---

## 2. Tier-Specific Model Provenance Verification (`T1`–`T4`)
All six tier-specific CatBoost models use identical hyperparameters (`depth=6, learning_rate=0.05, random_seed=42, class_weights=[1, 1.5, 2], eval_metric='Accuracy', early_stopping_rounds=50, use_best_model=True`) and contain **zero `FORBIDDEN_FEATURES`**:

| Tier | Source Model (`Modified Local`) | SHA-256 | Script | Feats / Trees (`Best Iter`) | Clean-Room Retrain Agreement (`T1`, `T1b`) |
|---|---|---|---|---:|---|
| `T1` | `research_paper\validation\stager_T1.cbm` (`2026-11-07 20:48:29`) | `90a091846e020b28b17768220b30f602c4b554aa1ea2b2261ec0b0fe8610dbef` | `investigate_t1_t1b.py` | 4 / 9 (`8`) | **Exact match:** `9` trees (`best_iter=8`), `Val T=0.6990`, `max\|dp\|=0.00e+00`, `100.00%` agree, `F1=0.3765` |
| `T1b` | `research_paper\validation\stager_T1b.cbm` (`2026-11-07 20:48:32`) | `4f9495eb7491af8305cc482e94ea7bfebced62b1ee639028ce71dedb45de306c` | `investigate_t1_t1b.py` | 5 / 71 (`70`) | **Exact match:** `71` trees (`best_iter=70`), `Val T=0.9620`, `max\|dp\|=0.00e+00`, `100.00%` agree, `F1=0.5692` |
| `T2a` | `experiments\_private\e00b_weights\stager_tier_specific_T2a.cbm` (`2026-12-10 17:22:34`) | `23454b03a95a6aa2d19bf239e2913b5379651be2fa65d5fb71b999c9a5e6a0ed` | `E00b_closeout\run.py` | 7 / 24 (`23`) | Trained on `train` / early-stopped on `val` (`Val T=0.5626`) |
| `T2b` | `experiments\_private\e00b_weights\stager_tier_specific_T2b.cbm` (`2026-12-10 17:22:37`) | `b03e95c76002ebdfc02d29bdb27126c0c58289e416d0cfc3c73eea861cd8c581` | `E00b_closeout\run.py` | 10 / 204 (`203`) | Trained on `train` / early-stopped on `val` (`Val T=1.0268`) |
| `T3` | `experiments\_private\e00b_weights\stager_tier_specific_T3.cbm` (`2026-12-10 17:22:39`) | `5af2fbbec22257ae041ca15ad945ea13af166fb88b7c743e2d98eaf59ade0a6e` | `E00b_closeout\run.py` | 15 / 146 (`145`) | Trained on `train` / early-stopped on `val` (`Val T=0.9908`) |
| `T4` | `experiments\_private\e00b_weights\stager_tier_specific_T4.cbm` (`2026-12-10 17:22:41`) | `daae83b838dada8a8f57d262ae35b278a16cb363c36a117c9502835480e969b3` | `E00b_closeout\run.py` | 31 / 60 (`59`) | Trained on `train` / early-stopped on `val` (`Val T=0.8554`) |

- Clean-room retrain weights for `T1`/`T1b` (`experiments\_private\e00c_verify\stager_{T1,T1b}_e00_clean.cbm`, SHA-256 `3a6565698aa013dd877ac9b65200ca00b2377cc3b62f1b8fbf5e3afa2dec6cea` and `4a76f1f88e137b61320726740655f8a259a61f9e374d7b244e586a47df8dfd03`) produced **identical test probability matrices (`max|dp| = 0.00e+00`)**, proving `stager_T1.cbm` and `stager_T1b.cbm` had zero test contamination during fitting. *(In `investigate_t1_t1b.py`, `test` was loaded in the parent script solely for an independent `stager_model.cbm` TreeSHAP calculation at lines 132–159, never passed to `model_t1.fit` or `model_t1b.fit`.)*

---

## 3. Four-Family Holm-Bonferroni Summary (`45` Contrasts)
1. **`staging` ($m=4$):** `sig@raw = 1` (`T4 vs T2b [mri_obs==1]`, $p_{\text{perm}}=0.0126$), **`sig@Holm = 0`** ($p_{\text{Holm}}=0.0504$). `T2b+MRI vs T2b` remains CI-only (`+0.0201 [+0.0014, +0.0396]`, $p_{\text{perm}}=0.0515$, $p_{\text{Holm}}=0.1545$).
2. **`forecasting` ($m=13$):** `sig@raw = 5`, **`sig@Holm = 4`** (`MMSE@12m` $p_{\text{Holm}}=0.0176$, `TOTSCORE@12m` $0.0013$, `MMSE@24m` $0.0330$, `TOTSCORE@24m` $0.0013$). `CDGLOBAL@24m vs Persistence` drops to $p_{\text{Holm}}=0.2556$. All `4` `+MRI` / `+Vitals` 12m MMSE ablations have $p_{\text{Holm}}=1.0000$.
3. **`conversion` ($m=18$):** `sig@raw = 17`, **`sig@Holm = 13`**. Primary `iii_AD_only_MCI_only` beats `Stage_only_LogReg` at all 3 horizons ($p_{\text{Holm}}=0.0018$) and beats `Stage+MMSE_LogReg` at 12m ($p_{\text{Holm}}=0.0020$) and 24m ($p_{\text{Holm}}=0.0288$), while 6m vs `Stage+MMSE` sits at $p_{\text{Holm}}=0.0820$.
4. **`sequence` ($m=10$):** `sig@raw = 7`, **`sig@Holm = 6`** (all 5 `current_visit` contrasts $p_{\text{Holm}}=0.0054\text{--}0.0145$, plus `next_visit Persistence vs CatBoost` $p_{\text{Holm}}=0.0010$; `next_visit BinaryMask vs Sentinel BiLSTM` drops from $p=0.0467$ to $p_{\text{Holm}}=0.1868$).

---

## 4. What Author Must Verify
1. Review `DECISIONS.md` section **(e)** — specifically confirm the post-hoc disclosure framing (`AD-only` models trained `2026-12-10 17:17:19–17:20:33`, after both `2026-10-28` initial test runs and `2026-12-10 16:42:44–17:08:55` `E00_freeze` test inspection).
2. Review the 5 LaTeX table snippets in `experiments\E00c_lock\latex\` (notably `table_paired_contrasts.tex` fits full-page `table*`; check spacing before copying into `paper\`).
3. Confirm whether to proceed to updating `paper\main.tex` / `paper\tables\` from `E00c_lock` as the single source of truth.
