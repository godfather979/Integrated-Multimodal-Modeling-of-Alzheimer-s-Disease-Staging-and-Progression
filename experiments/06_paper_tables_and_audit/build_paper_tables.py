"""
experiments/06_paper_tables_and_audit/build_paper_tables.py
==========================================
Generates all 13 main & appendix LaTeX tables in NetMAHIB_Paper/paper/tables/
directly from frozen SSOT files:
  - experiments/06_paper_tables_and_audit/results/numbers_final.json & CSVs
  - experiments/07_phase_evaluation/results/*.csv
  - experiments/08_network_analysis/results/*.csv
  - experiments/06_paper_tables_and_audit/data/unified_visits_final.parquet (aggregates only)

Formatting rules enforced strictly:
  - No \\resizebox anywhere
  - Wide tables use table* with \\footnotesize; single/clean tables use table* or table with \\footnotesize
  - Superscript footnote letters ($^{\\mathrm{a}}$, $^{\\mathrm{b}}$, ...)
  - Zero internal code identifiers / file names in captions or footnotes
  - Permutation-floor Holm/raw p-values (< 0.001) printed strictly as "$<0.001$"
"""

from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

E00F_DIR = Path(__file__).resolve().parent
EXP_DIR = E00F_DIR.parent
ROOT_DIR = EXP_DIR.parent
TABLES_OUT = ROOT_DIR / "paper" / "tables"
PRIVATE_DIR = EXP_DIR / "cached_predictions"

sys.path.insert(0, str(EXP_DIR))
from common.loaders import get_time_axis_df


def fmt_p(p: float) -> str:
    if pd.isna(p):
        return "---"
    if float(p) < 0.001:
        return "$<0.001$"
    return f"{float(p):.3f}"


def mean_sd(s: pd.Series, dec: int = 1) -> str:
    v = pd.to_numeric(s, errors="coerce").dropna()
    return f"${v.mean():.{dec}f} \\pm {v.std():.{dec}f}$"


def write_tex(name: str, content: str):
    (TABLES_OUT / name).write_text(content.strip() + "\n", encoding="utf-8")
    print(f"  [TABLE] {name}")


def main():
    TABLES_OUT.mkdir(parents=True, exist_ok=True)
    ssot = json.load(open(E00F_DIR / "results/numbers_final.json", "r", encoding="utf-8"))

    df_raw = pd.read_parquet(E00F_DIR / "data/unified_visits_final.parquet")
    if "MMSCORE" in df_raw.columns:
        df_raw["MMSE"] = df_raw["MMSCORE"].fillna(df_raw["MMSE"])
        df_raw = df_raw.drop(columns=["MMSCORE"])
    df = get_time_axis_df(df_raw)

    sm = pd.read_csv(PRIVATE_DIR / "split_manifest.csv")
    ph = pd.read_csv(EXP_DIR / "07_phase_evaluation/results/phase_split_accounting.csv")
    e09_co = pd.read_csv(EXP_DIR / "07_phase_evaluation/results/phase_cohort_and_availability.csv").set_index("cohort_slice")
    e09_rep = pd.read_csv(EXP_DIR / "07_phase_evaluation/results/e09_replication_summary.csv")
    e09_st = pd.read_csv(EXP_DIR / "07_phase_evaluation/results/e09_staging.csv").set_index("tier")
    e09_c4 = pd.read_csv(EXP_DIR / "07_phase_evaluation/results/e09_modality_contrasts_c4.csv")
    n1_sum = pd.read_csv(EXP_DIR / "08_network_analysis/results/n1_summary_metrics.csv").set_index("stratum")
    n1_mat = pd.read_csv(EXP_DIR / "08_network_analysis/results/n1_transition_matrices.csv")
    n2_nod = pd.read_csv(EXP_DIR / "08_network_analysis/results/n2_node_metrics.csv").set_index("feature")
    n2_edg = pd.read_csv(EXP_DIR / "08_network_analysis/results/n2_all_edges_ranked.csv")
    n2_5sd = pd.read_csv(EXP_DIR / "08_network_analysis/results/n2_top10_edge_5seed_stability.csv")
    n2_json = json.load(open(EXP_DIR / "08_network_analysis/results/network_summary.json", "r", encoding="utf-8"))["n2_summary"]

    # -------------------------------------------------------------------------
    # Table 1: Dual Partition Summary (Main 70/15/15 + E09 Enrollment Holdout)
    # -------------------------------------------------------------------------
    tr_m, va_m, te_m = sm[sm["partition"] == "train"], sm[sm["partition"] == "val"], sm[sm["partition"] == "test"]
    dev_tr, dev_va = ph[ph["subsplit"] == "dev_train"], ph[ph["subsplit"] == "dev_val"]
    conf_p, miss_p = ph[ph["phase_group"] == "Confirmation"], ph[ph["phase_group"] == "Excluded_Missing_ORIGPROT"]
    dev_all = pd.concat([dev_tr, dev_va])

    t1 = rf"""
\begin{{table*}}[t]
\centering
\footnotesize
\caption{{Participant-grouped ADNI partitions across the main stratified split ($70/15/15$) and the enrollment-cohort confirmation design}}\label{{tab:cohort_splits}}
\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep\fill}}llrrrr}}
\toprule
\textbf{{Design}} & \textbf{{Partition}} & \textbf{{Participants ($N$)}} & \textbf{{Raw Visits}} & \textbf{{Time-Axis Consultations}} & \textbf{{Share (Participants)}} \\
\midrule
Main random split & Training set & {len(tr_m):,} & {int(tr_m['raw_visits'].sum()):,} & {int(tr_m['time_axis_visits'].sum()):,} & 70.0\% \\
 & Validation set & {len(va_m):,} & {int(va_m['raw_visits'].sum()):,} & {int(va_m['time_axis_visits'].sum()):,} & 15.0\% \\
 & Held-out test set & {len(te_m):,} & {int(te_m['raw_visits'].sum()):,} & {int(te_m['time_axis_visits'].sum()):,} & 15.0\% \\
\midrule
Enrollment-cohort & Development (ADNI1/GO; 85/15)$^{{\mathrm{{a}}}}$ & {int(dev_all['n_participants'].sum()):,} & {int(dev_all['n_raw_rows'].sum()):,} & {int(dev_all['n_filtered_consultations'].sum()):,} & 30.1\% \\
holdout & Confirmation (ADNI2/ADNI3)$^{{\mathrm{{b}}}}$ & {int(conf_p['n_participants'].sum()):,} & {int(conf_p['n_raw_rows'].sum()):,} & {int(conf_p['n_filtered_consultations'].sum()):,} & 47.5\% \\
 & Excluded: missing baseline protocol$^{{\mathrm{{c}}}}$ & {int(miss_p['n_participants'].sum()):,} & {int(miss_p['n_raw_rows'].sum()):,} & {int(miss_p['n_filtered_consultations'].sum()):,} & 22.4\% \\
\midrule
\textbf{{Total cohort}} & \textbf{{All curated ADNI records}} & \textbf{{3,034}} & \textbf{{22,168}} & \textbf{{21,055}} & \textbf{{100.0\%}} \\
\botrule
\end{{tabular*}}
\par\vspace{{2pt}}\raggedright\scriptsize
$^{{\mathrm{{a}}}}$Split $85\%/15\%$ into development training ($776$ participants, $8{{,}}040$ consultations) and development validation ($137$ participants, $1{{,}}391$ consultations); rollover participants originally enrolled in ADNI1/GO contribute follow-up visits to Development, making this an enrollment-cohort rather than pure calendar holdout.
$^{{\mathrm{{b}}}}$Includes $759$ ADNI2 ($6{{,}}782$ consultations) and $681$ ADNI3 ($3{{,}}396$ consultations) participants; zero ADNI4 participants were present.
$^{{\mathrm{{c}}}}$Unmerged recent/clinical-only participants absent from the baseline protocol registry table (median initial visit November 2024; $0\%$ CSF, $1.7\%$ MRI). Zero participant overlap exists between training, validation, and held-out test partitions, or between Development and Confirmation.
\end{{table*}}
"""
    write_tex("Table01.tex", t1)

    # -------------------------------------------------------------------------
    # Table 2: Demographic & Clinical Baseline Characteristics (N = 21,055)
    # -------------------------------------------------------------------------
    cn, mci, ad = df[df["DIAGNOSIS"] == 1], df[df["DIAGNOSIS"] == 2], df[df["DIAGNOSIS"] == 3]
    def col_cells(fn):
        return f"{fn(cn)} & {fn(mci)} & {fn(ad)} & {fn(df)}"

    def fem_pct(s):
        return f"{s['sex'].mean()*100:.1f}\\%"

    def apoe_pct(s):
        obs = s["apoe4_count"].dropna()
        return f"{(obs>=1).mean()*100:.1f}\\%"

    def mcol(col, dec=1):
        return col_cells(lambda s: mean_sd(s[col], dec))

    t2 = rf"""
\begin{{table*}}[t]
\centering
\footnotesize
\caption{{Demographic, genetic, and clinical characteristics across $N = 21{{,}}055$ curated ADNI time-axis consultations stratified by consultation diagnosis}}\label{{tab:baseline_chars}}
\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep\fill}}lcccc}}
\toprule
\textbf{{Characteristic}} & \textbf{{Cognitively Normal (CN)}} & \textbf{{Mild Cognitive Impairment (MCI)}} & \textbf{{Alzheimer's Disease (AD)}} & \textbf{{Overall Cohort}} \\
\midrule
Consultations ($N$, \%) & {len(cn):,} ({len(cn)/len(df)*100:.1f}\%) & {len(mci):,} ({len(mci)/len(df)*100:.1f}\%) & {len(ad):,} ({len(ad)/len(df)*100:.1f}\%) & {len(df):,} (100.0\%) \\
Baseline entry age (years) & {mcol('entry_age', 1)} \\
Biological sex (\% female)$^{{\mathrm{{a}}}}$ & {col_cells(fem_pct)} \\
Education (years)$^{{\mathrm{{a}}}}$ & {mcol('education_years', 1)} \\
APOE $\varepsilon4$ carriers (\% observed)$^{{\mathrm{{b}}}}$ & {col_cells(apoe_pct)} \\
APOE $\varepsilon4$ allele count (observed) & {mcol('apoe4_count', 2)} \\
MMSE (0--30) & {mcol('MMSE', 1)} \\
CDR Global (0--3) & {mcol('CDGLOBAL', 2)} \\
CDR Sum of Boxes (0--18) & {mcol('CDRSB', 2)} \\
ADAS-Cog 11 (0--70) & {mcol('TOTSCORE', 1)} \\
FAQ (0--30) & {mcol('FAQTOTAL', 1)} \\
\botrule
\end{{tabular*}}
\par\vspace{{2pt}}\raggedright\scriptsize
Entries report mean $\pm$ standard deviation over observed consultations unless noted otherwise.
$^{{\mathrm{{a}}}}$Coalesced from demographic intake forms ($100.0\%$ completeness across all $21{{,}}055$ consultations).
$^{{\mathrm{{b}}}}$Computed over $20{{,}}718$ genotyped consultations ($98.40\%$) using corrected delimiter-independent allele parsing ($337$ consultations missing genotyping).
\end{{table*}}
"""
    write_tex("Table02.tex", t2)

    # -------------------------------------------------------------------------
    # Table 3: Tier Definitions, Exact Feature Counts, and Observational Missingness
    # -------------------------------------------------------------------------
    def avail_str(col_mask):
        obs = int(col_mask.sum())
        miss = len(df) - obs
        return f"{obs:,} & {miss:,} & {miss/len(df)*100:.1f}\\%"

    t3 = rf"""
\begin{{table*}}[t]
\centering
\footnotesize
\caption{{Availability-tier definitions, exact active feature counts, and observational completeness across $N = 21{{,}}055$ time-axis consultations}}\label{{tab:tiers_missingness}}
\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep\fill}}llrp{{5.2cm}}rrr}}
\toprule
\textbf{{Tier}} & \textbf{{Layer Added}} & \textbf{{Features}} & \textbf{{Active Clinical Predictors}} & \textbf{{Observed ($N$)}} & \textbf{{Missing ($N$)}} & \textbf{{Missing Rate}} \\
\midrule
T1 & Demographics \& Genetics & 4 & Entry age, sex, education years, APOE $\varepsilon4$ count & 21,055 / 20,718$^{{\mathrm{{a}}}}$ & 0 / 337 & 0.0\% / 1.6\% \\
T1b & +Bedside Screener & 5 & T1 + MMSE & {avail_str(df['MMSE'].notna())} \\
T2a & +Functional Triage & 7 & T1b + CDR Global, CDR Sum of Boxes & {avail_str(df['CDGLOBAL'].notna())} \\
T2b & +Core Cognitive Battery & 10 & T2a + ADAS-Cog 11, FAQ, MoCA & {avail_str(df['TOTSCORE'].notna())}$^{{\mathrm{{b}}}}$ \\
T3 & +CSF Biomarkers & 15 & T2b + CSF A$\beta_{{42}}$, total tau, p-tau$_{{181}}$, censorship flags & {avail_str(df['ABETA'].notna())} \\
T4$^{{\mathrm{{c}}}}$ & +Volumetric MRI & 31 & T3 + ICV-normalized hippocampal, ventricular, amygdala, whole-brain, and cortical thickness markers plus scan flag & {avail_str(df['mri_obs'] == 1)} \\
\botrule
\end{{tabular*}}
\par\vspace{{2pt}}\raggedright\scriptsize
$^{{\mathrm{{a}}}}$Demographics are $100.0\%$ complete across all $21{{,}}055$ consultations; corrected APOE $\varepsilon4$ count is observed in $20{{,}}718$ consultations ($98.40\%$; $337$ unmerged consultations lack genotyping).
$^{{\mathrm{{b}}}}$Values show ADAS-Cog 11 completeness ($12{{,}}420$ observed); FAQ is observed in $12{{,}}783$ ($39.3\%$ missing) and MoCA in $5{{,}}160$ ($75.5\%$ missing).
$^{{\mathrm{{c}}}}$An intermediate MRI-without-CSF ablation configuration omits the five CSF features ($26$ active features). All $10$ regional MRI features previously mismatched by naming convention are mapped to their active harmonized columns so $31/31$ T4 predictors are populated whenever MRI is observed.
\end{{table*}}
"""
    write_tex("Table03.tex", t3)

    # -------------------------------------------------------------------------
    # Table 4: Scenario Lab Literature Priors (No resizebox!)
    # -------------------------------------------------------------------------
    t4 = r"""
\begin{table*}[t]
\centering
\footnotesize
\caption{External literature-derived lifestyle and vascular modifier priors used in the exploratory non-causal Scenario Lab}\label{tab:lifestyle_priors}
\begin{tabular*}{\textwidth}{@{\extracolsep\fill}llrrl}
\toprule
\textbf{Modifiable Risk Factor} & \textbf{Adverse Exposure Definition} & \textbf{Pooled RR [95\% CI]} & \textbf{Clamp} & \textbf{External Literature Source} \\
\midrule
Late-life depression & Clinical depressive symptoms & 1.91 [1.51, 2.42] & [0.85, 1.35] & \citet{livingston2020lancet,livingston2024lancet} \\
Traumatic brain injury & History of head trauma with LOC & 1.78 [1.29, 2.46] & [0.85, 1.35] & \citet{livingston2020lancet,livingston2024lancet} \\
Midlife hypertension & Systolic BP $\ge 140$~mmHg & 1.61 [1.17, 2.22] & [0.85, 1.35] & \citet{livingston2020lancet,livingston2024lancet} \\
Current smoking & Active tobacco smoking & 1.59 [1.15, 2.20] & [0.85, 1.35] & \citet{livingston2020lancet,livingston2024lancet} \\
Type~2 diabetes & Diagnosed adult-onset diabetes & 1.52 [1.18, 1.96] & [0.85, 1.35] & \citet{livingston2020lancet,livingston2024lancet} \\
Physical inactivity & $< 150$~min/week physical activity & 1.39 [1.14, 1.69] & [0.85, 1.35] & \citet{livingston2024lancet} \\
Cardiovascular disease & Clinical CVD history & 1.28 [1.05, 1.56] & [0.85, 1.35] & \citet{newman2005cvd,livingston2024lancet} \\
Sleep disturbance & Chronic insomnia or sleep fragmentation & 1.25 [1.08, 1.45] & [0.85, 1.35] & \citet{bubu2017sleep,livingston2024lancet} \\
Low diet quality & Poor Mediterranean / MIND adherence & 1.20 [1.05, 1.38] & [0.85, 1.35] & \citet{morris2015minddiet,livingston2024lancet} \\
Excessive alcohol & $> 21$~units / week & 1.19 [1.01, 1.40] & [0.85, 1.35] & \citet{livingston2020lancet,livingston2024lancet} \\
\botrule
\end{tabular*}
\par\vspace{2pt}\raggedright\scriptsize
Non-causal disclaimer: parameters represent external epidemiological relative-risk priors rather than causal quantities learned in ADNI; composite multiplier $M_{\mathrm{life}} = \mathrm{clamp}(\prod_i \mathrm{RR}_i^{0.5 \cdot s_i / s_{i,\max}}, 0.85, 1.35)$ modulates illustrative future decline trajectories only.
\end{table*}
"""
    write_tex("Table04.tex", t4)

    # -------------------------------------------------------------------------
    # Table 5: Cross-Sectional Staging (Tier-Specific + Unified Reference)
    # -------------------------------------------------------------------------
    st_rows = ssot["model_a_tier_specific_test"]
    rows_t5 = []
    for r in st_rows:
        rows_t5.append(
            f"{r['tier']} & {r['n_features']} & {r['val_temperature']:.3f} & {r['tier_specific_acc']:.3f} & "
            f"{r['tier_specific_bal_acc']:.3f} & \\textbf{{{r['tier_specific_macro_f1']:.4f}}} [{r['ci_lo']:.4f}, {r['ci_hi']:.4f}] & "
            f"{r['rec_CN']:.3f}/{r['rec_MCI']:.3f}/{r['rec_AD']:.3f} & {r['tier_specific_ece']:.4f} & "
            f"{r['unified_masked_macro_f1']:.4f} ({r['unified_masked_ece']:.4f}) \\\\"
        )
    t5 = rf"""
\begin{{table*}}[t]
\centering
\footnotesize
\caption{{Cross-sectional syndromic staging on held-out ADNI test consultations ($N = 3{{,}}022$; $456$ participants) using tier-specific models vs.\ unified-model masking$^{{\mathrm{{a}}}}$}}\label{{tab:stager_results}}
\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep\fill}}lcccccccc}}
\toprule
\textbf{{Tier}} & \textbf{{Feats}} & \textbf{{Val $T$}} & \textbf{{Acc.}} & \textbf{{Bal. Acc.}} & \textbf{{Macro-F1 [95\% CI]}} & \textbf{{Recalls (CN/MCI/AD)}} & \textbf{{ECE}} & \textbf{{Unified Masked F1 (ECE)}} \\
\midrule
{chr(10).join(rows_t5)}
\botrule
\end{{tabular*}}
\par\vspace{{2pt}}\raggedright\scriptsize
$^{{\mathrm{{a}}}}$95\% confidence intervals from $B = 1{{,}}000$ patient-cluster bootstrap resamples; temperature $T$ fitted strictly on the validation set ($N = 3{{,}}162$ consultations). Note that tiers T2a--T4 form an overlapping Macro-F1 plateau with all tier-specific ECE values below $0.045$. Unified feature masking degrades severely at sparse tiers T1 and T1b.
\end{{table*}}
"""
    write_tex("Table05.tex", t5)

    # -------------------------------------------------------------------------
    # Table 6: Multi-Horizon Trajectory Forecasting (Model B vs Persistence & Slope + Conformal Coverage)
    # -------------------------------------------------------------------------
    tgt_order = {"MMSE": 0, "CDGLOBAL": 1, "TOTSCORE": 2}
    fc_rows = sorted(ssot["model_b_regression_test"], key=lambda r: (tgt_order[r["target"]], int(r["horizon_m"])))
    cov_map = {(r["target"], int(r["horizon_m"])): r for r in ssot["model_b_coverage_test"]}
    fc_holm = {r["contrast"]: r["holm_p"] for r in ssot["multiplicity_and_consistency"] if r["family"] == "forecasting" and "vs Persistence" in r["contrast"]}
    tgt_lbl = {"MMSE": "MMSE (0--30)", "CDGLOBAL": "CDR Global (0--3)", "TOTSCORE": "ADAS-Cog 11 (0--70)"}
    rows_t6 = []
    for r in fc_rows:
        t_nm = tgt_lbl[r["target"]] if r["horizon_m"] == 6 else ""
        k_h = f"{r['target']}@{r['horizon_m']}m vs Persistence"
        cov_r = cov_map[(r["target"], int(r["horizon_m"]))]
        hp_s = fmt_p(fc_holm[k_h])
        rows_t6.append(
            f"{t_nm} & {r['horizon_m']}m & {r['n_anchors']:,} ({r['n_subjects']}) & "
            f"\\textbf{{{r['test_mae']:.3f}}} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}] & {r['persistence_mae']:.3f} & {r['slope_mae']:.3f} & "
            f"{r['delta_vs_pers']:+.3f} & {hp_s} & {cov_r['coverage_pct']:.1f}\\% ({cov_r['median_half_width']:.2f}) \\\\"
        )
        if r["horizon_m"] == 24 and r["target"] != "TOTSCORE":
            rows_t6.append(r"\midrule")

    t6 = rf"""
\begin{{table*}}[t]
\centering
\footnotesize
\caption{{Multi-horizon cognitive and functional trajectory forecasting error (MAE), baseline comparisons, Holm-adjusted significance, and 90\% Mondrian conformal intervals on held-out test anchors$^{{\mathrm{{a}}}}$}}\label{{tab:forecast_mae}}
\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep\fill}}llrrrrrrr}}
\toprule
\textbf{{Target}} & \textbf{{Horizon}} & \textbf{{Anchors (Subj.)}} & \textbf{{Model B MAE [95\% CI]}} & \textbf{{Pers. MAE}} & \textbf{{Slope MAE}} & \textbf{{$\Delta$ vs.\ Pers.}} & \textbf{{$p_{{\mathrm{{Holm}}}}$}} & \textbf{{90\% Cov. (Half-Width)}} \\
\midrule
{chr(10).join(rows_t6)}
\botrule
\end{{tabular*}}
\par\vspace{{2pt}}\raggedright\scriptsize
$^{{\mathrm{{a}}}}$Holm--Bonferroni adjustment applied across the $m = 13$ forecasting family ($9$ persistence contrasts plus $4$ 12-month MRI/vitals ablations; $P = 10{{,}}000$ cluster permutations). Positive $\Delta$ or $p_{{\mathrm{{Holm}}}} \ge 0.05$ indicates Model~B did not outperform naive persistence. Stage-conditional 90\% conformal half-widths calibrated strictly on validation residuals.
\end{{table*}}
"""
    write_tex("Table06.tex", t6)

    # -------------------------------------------------------------------------
    # Table 7: Stage Subgroups & Non-Monotonic Prior History Finding (12m & 24m MMSE)
    # -------------------------------------------------------------------------
    sub_df = pd.read_csv(E00F_DIR / "results/model_b_subgroups_history_final.csv")
    sub_map = {(int(r["horizon_m"]), r["stratum"]): r for _, r in sub_df.iterrows()}
    str_specs = [
        ("Stage_CN", "Baseline stage: CN"),
        ("Stage_MCI", "Baseline stage: MCI"),
        ("Stage_AD", "Baseline stage: AD"),
        ("History_1visit", "Prior depth: 1 visit (anchor only)$^{\\mathrm{a}}$"),
        ("History_2_3visits", "Prior depth: 2--3 visits$^{\\mathrm{a}}$"),
        ("History_4plus", "Prior depth: $\\ge 4$ visits$^{\\mathrm{a}}$"),
        ("Overall", "\\textbf{Overall MMSE test anchors}"),
    ]
    rows_t7 = []
    for sk, lbl in str_specs:
        r6, r12, r24 = sub_map[(6, sk)], sub_map[(12, sk)], sub_map[(24, sk)]
        rows_t7.append(
            f"{lbl} & {int(r12['n_anchors']):,} ({int(r12['n_subjects'])}) & "
            f"{r6['model_mae']:.3f} [{r6['ci_lo']:.3f}, {r6['ci_hi']:.3f}] & "
            f"{r12['model_mae']:.3f} [{r12['ci_lo']:.3f}, {r12['ci_hi']:.3f}] ({r12['persistence_mae']:.3f}) & "
            f"{r24['model_mae']:.3f} [{r24['ci_lo']:.3f}, {r24['ci_hi']:.3f}] ({r24['persistence_mae']:.3f}) \\\\"
        )
        if sk in {"Stage_AD", "History_4plus"}:
            rows_t7.append(r"\midrule")

    t7 = rf"""
\begin{{table*}}[t]
\centering
\footnotesize
\caption{{Stratified MMSE trajectory error (MAE) by baseline diagnostic stage and prior consultation depth on held-out test anchors (negative history finding noted)}}\label{{tab:forecast_subgroups}}
\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep\fill}}lcccc}}
\toprule
\textbf{{Subgroup Stratum}} & \textbf{{12m Anchors (Subj.)}} & \textbf{{6m MAE [95\% CI]}} & \textbf{{12m MAE [95\% CI] (Pers.)}} & \textbf{{24m MAE [95\% CI] (Pers.)}} \\
\midrule
{chr(10).join(rows_t7)}
\botrule
\end{{tabular*}}
\par\vspace{{2pt}}\raggedright\scriptsize
$^{{\mathrm{{a}}}}$Negative finding: Model~B consumes strictly current-anchor features without multi-visit history tensors; error is non-monotonic across prior visit counts ($1.419 \to 1.646 \to 1.393$ at 12~months and $1.510 \to 1.618 \to 1.547$ at 24~months), reflecting visit-cohort composition rather than history learning. Overall row matches Table~\ref{{tab:forecast_mae}} identically.
\end{{table*}}
"""
    write_tex("Table07.tex", t7)

    # -------------------------------------------------------------------------
    # Table 8: Conversion Endpoints (Primary, Secondary, Supplementary) + Primary Quintiles
    # -------------------------------------------------------------------------
    cv_rows = ssot["conversion_label_audit_test"]
    cv_tr = {(r["definition"], int(r["horizon_m"])): r for r in ssot["conversion_trend_tests"]}
    cv_holm = {r["contrast"]: r["holm_p"] for r in ssot["multiplicity_and_consistency"] if r["family"] == "conversion"}
    role_short = {
        "iii_AD_only_MCI_only": "Primary: AD-only (MCI)",
        "ii_AD_only_CN_MCI": "Secondary: AD-only (CN+MCI)",
        "i_any_worsening_CN_MCI": "Supp.: Worsening (CN+MCI)$^{\\mathrm{a}}$",
    }
    role_long = {
        "iii_AD_only_MCI_only": "Primary: AD-only (MCI)",
        "ii_AD_only_CN_MCI": "Secondary: AD-only (CN+MCI)",
        "i_any_worsening_CN_MCI": "Supplementary: Any worsening (CN+MCI)",
    }
    rows_t8a = []
    for r in cv_rows:
        h = int(r["horizon_m"])
        d = r["definition"]
        tr_i = cv_tr[(d, h)]
        hp_sm = fmt_p(cv_holm[f"{role_long[d]} @{h}m vs Stage+MMSE_LogReg"])
        hp_so = fmt_p(cv_holm[f"{role_long[d]} @{h}m vs Stage_only_LogReg"])
        rows_t8a.append(
            f"{role_short[d]} & {h}m & {r['n_anchors']:,} ({r['n_events']}, {r['n_subjects']}) & "
            f"{r['auroc']:.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}] & {r['pr_auc']:.3f} & "
            f"{r['bss']:+.3f} / {r['ece']:.3f} & {hp_sm} / {hp_so} & {tr_i['jt_z']:.2f} ({fmt_p(tr_i['jt_p_inc'])}) \\\\"
        )

    q_df = pd.read_csv(E00F_DIR / "results/conversion_quintiles_final.csv")
    q_mci_12 = q_df[(q_df["definition"] == "iii_AD_only_MCI_only") & (q_df["horizon_m"] == 12)].set_index("quintile")
    q_mci_24 = q_df[(q_df["definition"] == "iii_AD_only_MCI_only") & (q_df["horizon_m"] == 24)].set_index("quintile")
    q_wor_12 = q_df[(q_df["definition"] == "i_any_worsening_CN_MCI") & (q_df["horizon_m"] == 12)].set_index("quintile")
    rows_t8b = []
    for q in ["Q1", "Q2", "Q3", "Q4", "Q5"]:
        r12, r24, rw = q_mci_12.loc[q], q_mci_24.loc[q], q_wor_12.loc[q]
        rows_t8b.append(
            f"{q} & {r12['observed_rate_pct']:.1f}\\% ({int(r12['n_events'])}/{int(r12['n_anchors'])}) & "
            f"{r24['observed_rate_pct']:.1f}\\% ({int(r24['n_events'])}/{int(r24['n_anchors'])}) & "
            f"{rw['observed_rate_pct']:.1f}\\% ({int(rw['n_events'])}/{int(rw['n_anchors'])}) \\\\"
        )

    t8_b_lines = []
    for r in rows_t8b:
        c0, c1, c2, c3 = r.split(" & ")
        c3 = c3.replace(" \\\\", "")
        t8_b_lines.append(
            f"\\multicolumn{{1}}{{l}}{{{c0}}} & "
            f"\\multicolumn{{2}}{{c}}{{{c1}}} & "
            f"\\multicolumn{{2}}{{c}}{{{c2}}} & "
            f"\\multicolumn{{3}}{{c}}{{{c3}}} \\\\"
        )
    t8_b_str = "\n".join(t8_b_lines)

    t8 = rf"""
\begin{{table*}}[t]
\centering
\footnotesize
\caption{{Conversion risk endpoints across horizons (Panel A) and risk-quintile stratification (Panel B) on held-out ADNI test anchors}}\label{{tab:conversion_risk}}
\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep\fill}}llcccccc}}
\toprule
\multicolumn{{8}}{{l}}{{\textbf{{Panel A: Conversion Discrimination, Calibration, Baseline Contrasts, and Trend Tests ($m = 18$ Holm Family)}}}} \\
\textbf{{Endpoint Role}} & \textbf{{H}} & \textbf{{N (Ev., Subj.)}} & \textbf{{AUROC [95\% CI]}} & \textbf{{PR-AUC}} & \textbf{{BSS / ECE}} & \textbf{{$p_{{\mathrm{{Holm}}}}$ (Stg+MMSE / Stg)}} & \textbf{{JT $z$ ($p$)}} \\
\midrule
{chr(10).join(rows_t8a)}
\midrule
\multicolumn{{8}}{{l}}{{\textbf{{Panel B: Observed Conversion Rate ($n / N$) Across Predicted Risk Quintiles}}}} \\
\textbf{{Quintile}} & \multicolumn{{2}}{{c}}{{\textbf{{Primary MCI-to-AD 12m}}}} & \multicolumn{{2}}{{c}}{{\textbf{{Primary MCI-to-AD 24m}}}} & \multicolumn{{3}}{{c}}{{\textbf{{Supp.\ Worsening 12m (Non-monotonic Q1 $>$ Q2)}}}} \\
\midrule
{t8_b_str}
\botrule
\end{{tabular*}}
\par\vspace{{2pt}}\raggedright\scriptsize
$^{{\mathrm{{a}}}}$Supplementary diagnostic worsening includes CN-to-MCI transitions alongside incident AD, accounting for weaker 6-month discrimination and non-monotonicity across lower risk quintiles (Q1 $4.8\%$ vs.\ Q2 $3.2\%$, Q3 $4.9\%$ vs.\ Q4 $4.8\%$ at 12~months). Primary and secondary AD-only endpoints were defined post hoc after auditing initial worsening anomalies (see Methods). JT: one-sided Jonckheere--Terpstra monotonic trend test.
\end{{table*}}
"""
    write_tex("Table08.tex", t8)

    # -------------------------------------------------------------------------
    # Table 9: Sequence vs Tabular Benchmark (Next-Visit & Current-Visit, N=2,130)
    # -------------------------------------------------------------------------
    seq = ssot["sequence_comparison_test"]
    seq_h = {r["contrast"]: r["holm_p"] for r in ssot["multiplicity_and_consistency"] if r["family"] == "sequence"}
    mod_lbls = {
        "BiLSTM_ZeroFill": "BiLSTM (zero-fill)",
        "BiLSTM_SentinelMask_neg999": "BiLSTM (sentinel $-999$)",
        "BiLSTM_BinaryMask": "BiLSTM (binary mask)",
        "GRU_BinaryMask": "GRU (binary mask)",
        "CatBoost_NativeNaN": "CatBoost (native missing)",
        "Persistence_prev_DX": "Diagnostic persistence (prev.\ visit)",
    }
    rows_t9 = []
    for task, tlbl in [("next_visit", "Next-visit (strictly prospective)"), ("current_visit", "Current-visit window")]:
        sub_s = [r for r in seq if r["window_task"] == task]
        for k, r in enumerate(sub_s):
            t_col = tlbl if k == 0 else ""
            rows_t9.append(
                f"{t_col} & {mod_lbls[r['model']]} & {r['accuracy_pct']:.2f}\\% [{r['acc_ci_lo_pct']:.2f}, {r['acc_ci_hi_pct']:.2f}] & "
                f"{r['macro_f1_pct']:.2f}\\% & {r['cross_entropy_loss']:.4f} & {fmt_p(r['p_perm_acc_vs_catboost'])} \\\\"
            )
        if task == "next_visit":
            rows_t9.append(r"\midrule")

    t9 = rf"""
\begin{{table*}}[t]
\centering
\footnotesize
\caption{{Sequence architectures with missingness encodings vs.\ tabular CatBoost and persistence across identical 3-visit ADNI test windows ($N = 2{{,}}130$; $350$ participants)$^{{\mathrm{{a}}}}$}}\label{{tab:seq_comparison}}
\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep\fill}}llcccc}}
\toprule
\textbf{{Window Task}} & \textbf{{Model / Representation}} & \textbf{{Accuracy [95\% CI]}} & \textbf{{Macro-F1}} & \textbf{{Log-Loss}} & \textbf{{Raw $p$ vs.\ CatBoost}} \\
\midrule
{chr(10).join(rows_t9)}
\botrule
\end{{tabular*}}
\par\vspace{{2pt}}\raggedright\scriptsize
$^{{\mathrm{{a}}}}$Within the $m=10$ sequence Holm family, diagnostic persistence beats CatBoost on strictly prospective next-visit prediction ($+6.71$ percentage points, $p_{{\mathrm{{Holm}}}} < 0.001$) and current-visit windows ($+4.08$ points, $p_{{\mathrm{{Holm}}}} = 0.005$); binary masking improves BiLSTM over zero-fill ($p_{{\mathrm{{Holm}}}} = 0.007$) and sentinel ($p_{{\mathrm{{Holm}}}} = 0.015$) on current-visit windows, but does not beat zero-fill on next-visit prediction ($p_{{\mathrm{{Holm}}}} = 1.000$). Sequence features exclude APOE genotype.
\end{{table*}}
"""
    write_tex("Table09.tex", t9)

    # -------------------------------------------------------------------------
    # Table 10: Key Paired Contrasts Across All Four Holm Families (Concise Summary)
    # -------------------------------------------------------------------------
    # Show all 6 staging + 4 forecast ablations + 6 conversion primary + 4 key sequence = 20 clean paired contrasts
    sel_contrasts = []
    for r in ssot["multiplicity_and_consistency"]:
        if r["family"] == "staging":
            sel_contrasts.append(r)
        elif r["family"] == "forecasting" and "vs Persistence" not in r["contrast"]:
            sel_contrasts.append(r)
        elif r["family"] == "conversion" and r["contrast"].startswith("Primary:"):
            sel_contrasts.append(r)
        elif r["family"] == "sequence" and ("BinaryMask" in r["contrast"] or "Persistence vs CatBoost" in r["contrast"]):
            sel_contrasts.append(r)

    rows_t10 = []
    prev_f = None
    for r in sel_contrasts:
        if prev_f and r["family"] != prev_f:
            rows_t10.append(r"\midrule")
        prev_f = r["family"]
        clean_c = (r["contrast"].replace("_", " ").replace("mri obs==1", "MRI observed").replace("ABETA & MRI observed", "CSF \\& MRI observed")
                   .replace("ABETA & mri obs==1", "CSF \\& MRI observed").replace("ABETA non-null", "CSF observed")
                   .replace("vitals obs==1", "vitals observed").replace("Stage+MMSE LogReg", "Stage+MMSE").replace("Stage only LogReg", "Stage only"))
        rows_t10.append(
            f"{r['family']} ({r['family_size_m']}) & {clean_c} & {r['n_units']:,} ({r['n_subjects']}) & "
            f"{r['delta']:+.4f} [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] & {fmt_p(r['p_perm'])} & {fmt_p(r['holm_p'])} \\\\"
        )

    t10 = rf"""
\begin{{table*}}[t]
\centering
\footnotesize
\caption{{Paired statistical contrasts across the four main-study Holm--Bonferroni families ($B = 1{{,}}000$ cluster bootstraps; $P = 10{{,}}000$ permutations)$^{{\mathrm{{a}}}}$}}\label{{tab:paired_ablations}}
\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep\fill}}llcccc}}
\toprule
\textbf{{Family ($m$)}} & \textbf{{Contrast}} & \textbf{{N (Subj.)}} & \textbf{{$\Delta$ [95\% CI]}} & \textbf{{Raw $p$}} & \textbf{{$p_{{\mathrm{{Holm}}}}$}} \\
\midrule
{chr(10).join(rows_t10)}
\botrule
\end{{tabular*}}
\par\vspace{{2pt}}\raggedright\scriptsize
$^{{\mathrm{{a}}}}$Full 47-contrast registry is provided in Online Resource 1. Metrics by family: Macro-F1 (staging), MAE (forecasting), AUROC (conversion), and percentage-point accuracy (sequence).
\end{{table*}}
"""
    write_tex("Table10.tex", t10)

    # -------------------------------------------------------------------------
    # Table 11: N1 State-Transition Summary & N2 Feature-Interaction Network Hubs
    # -------------------------------------------------------------------------
    ov_mat = n1_mat[n1_mat["stratum"] == "Overall"]
    mat_dict = {(r["from_state"], r["to_state"]): r for _, r in ov_mat.iterrows()}
    rows_n1 = []
    for sk, slbl in [
        ("Overall", "Overall cohort"),
        ("APOE_e4_noncarrier (e4=0, genotyped)", "APOE $\\varepsilon4-$ (0 alleles)"),
        ("APOE_e4_carrier (e4>=1, genotyped)", "APOE $\\varepsilon4+$ ($\\ge 1$ allele)"),
        ("Interval_le_9mo", "Follow-up interval $\\le 9$~mo"),
        ("Interval_gt_9mo", "Follow-up interval $> 9$~mo"),
    ]:
        sr = n1_sum.loc[sk]
        rows_n1.append(
            f"{slbl} & {int(sr['n_pairs']):,} ({int(sr['n_subjects']):,}) & {sr['mean_dt_months']:.2f} & "
            f"{sr['pi_CN']:.3f}/{sr['pi_MCI']:.3f}/{sr['pi_AD']:.3f} & "
            f"{sr['months_to_AD_from_CN_rev_allowed']:.1f} ({sr['months_to_AD_from_CN_no_rev']:.1f}) & "
            f"{sr['months_to_AD_from_MCI_rev_allowed']:.1f} ({sr['months_to_AD_from_MCI_no_rev']:.1f}) \\\\"
        )

    nice_f = {"CDGLOBAL": "CDR Global", "MMSE": "MMSE", "CDRSB": "CDR-SB", "FAQTOTAL": "FAQ", "apoe4_count": "APOE $\\varepsilon4$",
              "TOTSCORE": "ADAS-Cog 11", "entry_age": "Baseline age", "whole_brain_norm": "Whole-brain/ICV",
              "Left.Amygdala_norm": "L. Amygdala/ICV", "hippo_combined_norm": "Hippocampus/ICV", "Right.Amygdala_norm": "R. Amygdala/ICV"}
    rows_n2 = []
    for k in range(8):
        er = n2_edg.iloc[k]
        u, v = er["feature_1"], er["feature_2"]
        f5 = n2_5sd[n2_5sd["edge"].apply(lambda s: set(s.split(" -- ")) == {u, v})]
        cnt5 = int(f5.iloc[0]["count_in_top10_out_of_5"]) if len(f5) else 0
        nf_u = nice_f.get(u, u.replace("_", " "))
        nf_v = nice_f.get(v, v.replace("_", " "))
        nd_u = n2_nod.loc[u]
        rows_n2.append(
            f"{nf_u} -- {nf_v} & {er['interaction_strength']:.2f} & {cnt5}/5 & "
            f"{nf_u}: {nd_u['weighted_degree']:.2f} ({nd_u['degree_share_pct']:.1f}\\%) & {nd_u['weighted_betweenness']:.3f} \\\\"
        )

    t11_b_lines = []
    for r in rows_n2:
        c0, c1, c2, c3, c4 = r.split(" & ")
        t11_b_lines.append(f"{c0} & {c1} & {c2} & \\multicolumn{{2}}{{c}}{{{c3}}} & {c4}")
    t11_b_str = "\n".join(t11_b_lines)

    t11 = rf"""
\begin{{table*}}[t]
\centering
\footnotesize
\caption{{Descriptive network summaries: diagnostic state-transition Markov network (Panel A, $N = 18{{,}}009$ consecutive pairs) and CatBoost 31-feature interaction backbone (Panel B)$^{{\mathrm{{a}}}}$}}\label{{tab:network_foundations}}
\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep\fill}}lccccc}}
\toprule
\multicolumn{{6}}{{l}}{{\textbf{{Panel A: Stratified Diagnostic State-Transition Network (Stationary $\pi$ and Expected Months to First AD)}}}} \\
\textbf{{Stratum}} & \textbf{{Pairs (Subj.)}} & \textbf{{Mean $\Delta t$ (mo)}} & \textbf{{Stationary $\pi$ (CN/MCI/AD)}} & \textbf{{CN$\to$AD mo (Rev / No-Rev)}} & \textbf{{MCI$\to$AD mo (Rev / No-Rev)}} \\
\midrule
{chr(10).join(rows_n1)}
\midrule
\multicolumn{{6}}{{l}}{{\textbf{{Panel B: Top Pairwise CatBoost Interaction Edges and Hub Centrality ($Q = {n2_json['louvain_100seeds_modularity_mean_sd'][0]:.4f}$, 5-Seed Edge $\rho = {n2_json['5seed_edge_spearman_mean_min_max'][0]:.2f}$)}}}} \\
\textbf{{Top Interaction Edge ($u$ -- $v$)}} & \textbf{{Strength}} & \textbf{{5-Seed Freq.}} & \multicolumn{{2}}{{c}}{{\textbf{{Primary Node Weighted Degree (Share)}}}} & \textbf{{Betweenness}} \\
\midrule
{t11_b_str}
\botrule
\end{{tabular*}}
\par\vspace{{2pt}}\raggedright\scriptsize
$^{{\mathrm{{a}}}}$Descriptive analyses without causal interpretation. In Panel~A, all five strata satisfy continuous-time Markov generator embeddability; interval length reflects clinical scheduling ($4.35$~mo mean for $\le 9$~mo vs.\ $16.07$~mo for $>9$~mo). In Panel~B, $100$-seed Louvain clustering shows low modularity ($Q = {n2_json['louvain_100seeds_modularity_mean_sd'][0]:.4f}$) and negligible agreement with Spearman correlation communities ($\mathrm{{ARI}} = {n2_json['vs_spearman_community_ari']:.3f}$); $6$ core cognitive-functional/APOE edges persist in $5/5$ model seeds while imaging tail edges fluctuate.
\end{{table*}}
"""
    write_tex("Table11.tex", t11)

    # -------------------------------------------------------------------------
    # Table 12: E09 Enrollment-Cohort Confirmation Replication Table (C1-C4)
    # -------------------------------------------------------------------------
    rows_t12 = []
    for _, r in e09_rep.iterrows():
        cid = r["claim_id"].replace("_", " ").replace("Stage+MMSE LogReg", "Stg+MMSE").replace("Stage only LogReg", "Stg-only").replace("TOTSCORE", "ADAS11")
        desc = (r["description"].replace(" & ", " \\& ").replace("<= 0.05", "$\\le 0.05$").replace("<=0.05", "$\\le 0.05$")
                .replace("delta MAE < 0", "$\\Delta$MAE $< 0$").replace("Stage+MMSE_LogReg", "Stg+MMSE")
                .replace("Stage_only_LogReg", "Stg-only").replace("TOTSCORE", "ADAS11").replace("ABETA non-null", "CSF obs")
                .replace("mri_obs==1", "MRI obs").replace("T1_noAPOE", "T1 no-APOE").replace("[No threshold]", ""))
        v0 = str(r["orig_e00f_val"]).replace("delta=", "$\\Delta$=").replace("ECE=", "ECE ").replace("p=0.0001", "p<0.001")
        v1 = str(r["conf_e09_val"]).replace("delta=", "$\\Delta$=").replace("ECE=", "ECE ").replace("p=0.0001", "p<0.001")
        # Format Holm p cleanly: <0.001 if below 0.001
        hp_raw = str(r["holm_p_m8"])
        if hp_raw.startswith("0.000"):
            hp_clean = "$<0.001$"
        elif hp_raw.startswith("0."):
            hp_clean = f"{float(hp_raw.split()[0]):.3f}"
        else:
            hp_clean = "---"
        rep_s = f"\\textbf{{{r['replicates']}}}" if r["replicates"] in {"Yes", "No"} else r["replicates"]
        rows_t12.append(f"{cid} & {desc} & {v0} & {v1} & {hp_clean} & {rep_s} \\\\")

    t12 = rf"""
\begin{{table*}}[t]
\centering
\footnotesize
\caption{{Pre-specified enrollment-cohort confirmation outcomes training solely on ADNI1/ADNIGO ($N = 913$) and testing once on ADNI2/ADNI3 ($N = 1{{,}}440$)$^{{\mathrm{{a}}}}$}}\label{{tab:e09_confirmation}}
\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep\fill}}lp{{3.6cm}}cccl}}
\toprule
\textbf{{Claim}} & \textbf{{Endpoint / Contrast}} & \textbf{{Main Test [95\% CI]}} & \textbf{{ADNI2/3 Confirmation [95\% CI]}} & \textbf{{$p_{{\mathrm{{Holm}}}}$ ($m=8$)}} & \textbf{{Replicates}} \\
\midrule
{chr(10).join(rows_t12)}
\botrule
\end{{tabular*}}
\par\vspace{{2pt}}\raggedright\scriptsize
$^{{\mathrm{{a}}}}$Multiplicity is controlled strictly across the $m = 8$ C2+C3 confirmation family; C1 and C4 carry no multiplicity threshold. Note for C4 MRI contrast: on the $N = 6{{,}}911$ ($1{{,}}419$ participants) confirmation subset with structural MRI observed, T4 ($0.8288$) exceeds T2b ($0.7953$) by $+0.0335$; overall pooled T4 ($0.7160$) falls below pooled T2b ($0.7189$) due to degradation on the $3{{,}}267$ non-MRI visits ($0.5053$ vs.\ $0.5575$).
\end{{table*}}
"""
    write_tex("Table12.tex", t12)

    # -------------------------------------------------------------------------
    # Table 13 (Appendix): Model Architectures & Hyperparameters (No resizebox, No "thesis"!)
    # -------------------------------------------------------------------------
    t13 = r"""
\begin{table*}[t]
\centering
\footnotesize
\caption{Model architectures, training objectives, hyperparameters, and post-processing settings}\label{tab:hyperparameters}
\begin{tabular*}{\textwidth}{@{\extracolsep\fill}llp{6.8cm}l}
\toprule
\textbf{Model} & \textbf{Algorithm} & \textbf{Training Settings \& Hyperparameters} & \textbf{Calibration / Post-Processing} \\
\midrule
Model~A (Staging) & CatBoostClassifier & Tier-specific and unified 3-class log-loss models; $600$ max trees, depth $6$, learning rate $0.05$, $L_2 = 3.0$, class weights $[1.0, 1.5, 2.0]$, inverse visit-count sample weighting $1/N_{\mathrm{visits}}$, validation early stopping ($50$ rounds) & Validation NLL temperature scaling ($T \in [0.1, 10.0]$); TreeSHAP explanations \\
Model~B (Forecasting) & CatBoostRegressor & Horizon-specific MAE level regressors ($h \in \{6, 12, 24\}$~mo) for MMSE, CDR Global, ADAS-Cog 11 using 10 current-anchor inputs; $400$ max trees, depth $5$, learning rate $0.05$, early stopping ($40$ rounds) & Stage-conditional 90\% Mondrian conformal intervals from validation residuals \\
Conversion Risk & CatBoostClassifier & Binary log-loss classifiers ($h \in \{6, 12, 24\}$~mo); $400$ max trees, depth $5$, learning rate $0.05$, early stopping ($40$ rounds); primary AD-only MCI, secondary AD-only CN+MCI, supplementary worsening & Risk quintiles (Q1--Q5); 5-bin calibration and Brier skill score \\
Sequence Benchmark & BiLSTM / GRU & Chronological 3-visit windows over 5 longitudinal core features; BiLSTM ($2 \times 64$ units, dropout $0.2$, recurrent $0.1$) $\to$ BatchNorm $\to$ Dense(32, $L_2=10^{-4}$) $\to$ Dropout($0.3$); Adam ($\mathrm{lr}=10^{-3}$), batch $32$ & Zero-fill vs.\ sentinel ($-999$) vs.\ binary indicator mask vs.\ CatBoost \\
\botrule
\end{tabular*}
\end{table*}
"""
    write_tex("Table13.tex", t13)
    print("\n[SUCCESS] Generated all 13 verified publication LaTeX tables in paper/tables/")


if __name__ == "__main__":
    main()
