"""
Generate paper/ESM_1.tex (Online Resource 1) directly from frozen 06_paper_tables_and_audit, 07_phase_evaluation, and 08_network_analysis CSVs
and experiments/figures/ESM_S*/caption.tex.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
E00F = ROOT / "experiments" / "06_paper_tables_and_audit" / "results"
E09 = ROOT / "experiments" / "07_phase_evaluation" / "results"
ENET = ROOT / "experiments" / "08_network_analysis" / "results"
FIGS = ROOT / "experiments" / "figures"
OUT = ROOT / "paper" / "ESM_1.tex"


def fmt_p(p):
    if pd.isna(p):
        return "---"
    return "$<0.001$" if float(p) < 0.001 else f"{float(p):.3f}"


def esc(s: str) -> str:
    return (
        str(s)
        .replace("_", " ")
        .replace("&", r"\&")
        .replace("mri obs==1", "MRI observed")
        .replace("ABETA non-null", "CSF observed")
        .replace("vitals obs==1", "vitals observed")
        .replace("Stage+MMSE LogReg", "Stg+MMSE LogReg")
        .replace("Stage only LogReg", "Stg-only LogReg")
        .replace("T1 noAPOE", "T1 no-APOE")
        .replace("T2b noAPOE", "T2b no-APOE")
    )


def main():
    caps = {}
    for k, folder in [("S1", "ESM_S1_history"), ("S2", "ESM_S2_scenario"), ("S3", "ESM_S3_local_shap"), ("S4", "ESM_S4_lomo")]:
        raw = (FIGS / folder / "caption.tex").read_text(encoding="utf-8").strip()
        prefix = f"\\textbf{{Fig. {k}}} "
        if raw.startswith(prefix):
            raw = raw[len(prefix):]
        caps[k] = raw

    holm_df = pd.read_csv(E00F / "paired_contrasts_holm_final.csv")
    holm_rows = []
    prev_f = None
    for _, r in holm_df.iterrows():
        if prev_f and r["family"] != prev_f:
            holm_rows.append(r"\midrule")
        prev_f = r["family"]
        sig_s = "Yes" if bool(r["holm_sig_p05"]) else "No"
        if bool(r["disagree_ci_vs_holm"]):
            sig_s += " (CI/Holm div.)"
        holm_rows.append(
            f"{r['family']} ({int(r['family_size_m'])}) & {esc(r['contrast'])} & "
            f"{int(r['n_units']):,} ({int(r['n_subjects'])}) & "
            f"{r['delta']:+.4f} [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] & "
            f"{fmt_p(r['p_perm'])} & {fmt_p(r['holm_p'])} & {sig_s} \\\\"
        )

    nod_df = pd.read_csv(ENET / "n2_node_metrics.csv")
    nice_map = {
        "CDGLOBAL": "CDR Global", "MMSE": "MMSE", "CDRSB": "CDR-SB", "FAQTOTAL": "FAQ",
        "apoe4_count": r"APOE $\varepsilon4$ count", "TOTSCORE": "ADAS-Cog 11",
        "entry_age": "Baseline age", "whole_brain_norm": "Whole-brain / ICV",
        "Left.Amygdala_norm": "Left amygdala / ICV", "hippo_combined_norm": "Combined hippocampus / ICV",
        "Right.Amygdala_norm": "Right amygdala / ICV",
        "rh_middletemporal_thickness_combat": "RH middle temporal thickness",
        "mri_gap_months": "MRI-to-visit gap (mo)", "PTAU": r"CSF p-tau$_{181}$",
        "lh_entorhinal_thickness_combat": "LH entorhinal thickness",
        "rh_entorhinal_thickness_combat": "RH entorhinal thickness", "MOCA": "MoCA",
        "hippo_asymmetry": "Hippocampal asymmetry", "education_years": "Education (years)",
        "rh_precuneus_thickness_combat": "RH precuneus thickness",
        "lateral_ventricle_combined_norm": "Lateral ventricles / ICV",
        "ABETA_censored": r"CSF A$\beta_{42}$ censored flag", "TAU_censored": "CSF tau censored flag",
        "sex": "Biological sex", "lh_middletemporal_thickness_combat": "LH middle temporal thickness",
        "mri_obs": "MRI observed indicator", "rh_fusiform_thickness_combat": "RH fusiform thickness",
        "lh_precuneus_thickness_combat": "LH precuneus thickness", "TAU": "CSF total tau",
        "lh_fusiform_thickness_combat": "LH fusiform thickness", "ABETA": r"CSF A$\beta_{42}$",
    }
    nod_rows = []
    for idx, r in nod_df.iterrows():
        nm = nice_map.get(r["feature"], esc(r["feature"]))
        nod_rows.append(
            f"{idx+1} & {nm} & {r['weighted_degree']:.2f} & {r['degree_share_pct']:.2f}\\% & "
            f"{r['weighted_betweenness']:.4f} & {int(r['consensus_louvain_comm'])} & {int(r['spearman_louvain_comm'])} \\\\"
        )

    sh_df = pd.read_csv(E09 / "phase_distribution_shift.csv")
    sh_rows = []
    for _, r in sh_df.iterrows():
        lbl = str(r["cohort_slice"]).strip().replace("+", " / ").replace("  - ", "-- ")
        age_s = str(r["entry_age_mean_sd"]).replace("+/-", r"$\pm$")
        mmse_s = str(r["mmse_bl_mean_sd"]).replace("+/-", r"$\pm$")
        sh_rows.append(
            f"{lbl} & {int(r['n_subjects']):,} ({int(r['n_consultations']):,}) & {age_s} & "
            f"{r['female_pct']:.1f}\\% & {r['apoe4_carrier_subj_pct']:.1f}\\% & "
            f"{r['bl_CN_pct']:.1f}/{r['bl_MCI_pct']:.1f}/{r['bl_AD_pct']:.1f} & "
            f"{mmse_s} & {r['csf_visit_pct']:.1f}\\% & {r['mri_visit_pct']:.1f}\\% \\\\"
        )

    sha = (ROOT / "experiments" / "07_phase_evaluation" / "PRESPEC.sha256").read_text(encoding="utf-8").strip().split()[0]

    tex = rf"""\documentclass[pdflatex,sn-basic]{{sn-jnl}}
\usepackage{{graphicx}}
\graphicspath{{{{esm_figures/}}}}
\usepackage{{amsmath,amssymb,amsfonts}}
\usepackage{{booktabs}}
\usepackage{{longtable}}
\usepackage{{url}}

\renewcommand{{\thefigure}}{{S\arabic{{figure}}}}
\renewcommand{{\thetable}}{{S\arabic{{table}}}}
\raggedbottom

\begin{{document}}

\title[Online Resource 1: Supplementary Material]{{Online Resource 1: Supplementary Figures, Complete Multiplicity Registry, Network Centralities, and Protocol-Shift Audit}}

\subtitle{{Supplementary Material for: ``A Leakage-Controlled, Missingness-Aware Digital Twin for Alzheimer's Disease Staging, Cognitive Forecasting and Conversion Risk'' (Network Modeling Analysis in Health Informatics and Bioinformatics)}}

\author[1]{{\fnm{{Mihit}} \sur{{Singasane}}}}
\author[1]{{\fnm{{Ria}} \sur{{Talsania}}}}
\author[1]{{\fnm{{Ved}} \sur{{Thakker}}}}
\author*[1]{{\fnm{{Swapnali}} \sur{{Kurhade}}}}
\affil*[1]{{\orgdiv{{Department of Computer Engineering}}, \orgname{{Sardar Patel Institute of Technology}}, \orgaddress{{\city{{Mumbai}}, \postcode{{400058}}, \country{{India}}}}}}

\maketitle

\section*{{S1. Supplementary Figures (Figs.~S1--S4)}}

\begin{{figure*}}[htbp]
\centering
\includegraphics[width=\textwidth]{{FigS1.pdf}}
\caption{{{caps['S1']}}}\label{{fig:s1_history}}
\end{{figure*}}

\begin{{figure*}}[htbp]
\centering
\includegraphics[width=\textwidth]{{FigS2.pdf}}
\caption{{{caps['S2']}}}\label{{fig:s2_scenario}}
\end{{figure*}}

\begin{{figure*}}[htbp]
\centering
\includegraphics[width=\textwidth]{{FigS3.pdf}}
\caption{{{caps['S3']}}}\label{{fig:s3_local_shap}}
\end{{figure*}}

\begin{{figure*}}[htbp]
\centering
\includegraphics[width=\textwidth]{{FigS4.pdf}}
\caption{{{caps['S4']}}}\label{{fig:s4_lomo}}
\end{{figure*}}

\clearpage
\section*{{S2. Complete 47-Contrast Holm--Bonferroni Multiplicity Registry}}

Table~\ref{{tab:s1_holm47}} compiles every paired statistical contrast across all four main-study families ($B = 1{{,}}000$ patient-cluster bootstraps; $P = 10{{,}}000$ paired cluster permutations; permutation-floor values $< 0.001$ reported strictly as $<0.001$).

{{\footnotesize
\begin{{longtable}}{{lp{{5.6cm}}rrrrl}}
\caption{{Full 47-contrast Holm--Bonferroni multiplicity registry on held-out ADNI test cohorts}}\label{{tab:s1_holm47}} \\
\toprule
\textbf{{Family ($m$)}} & \textbf{{Paired Contrast}} & \textbf{{N (Subj.)}} & \textbf{{$\Delta$ [95\% CI]}} & \textbf{{Raw $p$}} & \textbf{{$p_{{\mathrm{{Holm}}}}$}} & \textbf{{Holm $\alpha=0.05$}} \\
\midrule
\endfirsthead
\toprule
\textbf{{Family ($m$)}} & \textbf{{Paired Contrast}} & \textbf{{N (Subj.)}} & \textbf{{$\Delta$ [95\% CI]}} & \textbf{{Raw $p$}} & \textbf{{$p_{{\mathrm{{Holm}}}}$}} & \textbf{{Holm $\alpha=0.05$}} \\
\midrule
\endhead
\midrule
\multicolumn{{7}}{{r}}{{\textit{{Continued on next page}}}} \\
\endfoot
\bottomrule
\endlastfoot
{chr(10).join(holm_rows)}
\end{{longtable}}
}}

\clearpage
\section*{{S3. Full 31-Node Feature-Interaction Network Metrics}}

Table~\ref{{tab:s2_n2nodes}} provides weighted degree, total weight share, weighted betweenness centrality, and community assignments across all $31$ predictors in the tier-specific T4 CatBoost interaction network ($Q = 0.0496 \pm 0.0014$ over $100$ Louvain seeds; consensus vs.\ Spearman community agreement $\mathrm{{ARI}} = 0.012$).

\begin{{table*}}[htbp]
\centering
\footnotesize
\caption{{Complete 31-node weighted centrality metrics and community assignments for the T4 CatBoost second-order interaction network}}\label{{tab:s2_n2nodes}}
\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep\fill}}rlrrrrr}}
\toprule
\textbf{{Rank}} & \textbf{{Feature}} & \textbf{{Weighted Degree}} & \textbf{{Weight Share}} & \textbf{{Betweenness}} & \textbf{{T4 Louvain}} & \textbf{{Spearman Comm.}} \\
\midrule
{chr(10).join(nod_rows)}
\botrule
\end{{tabular*}}
\end{{table*}}

\clearpage
\section*{{S4. Pre-Specified Confirmation Protocol and Cohort Distribution Shift}}

The enrollment-cohort confirmation protocol was cryptographically locked before model training (\texttt{{SHA-256: {sha}}}). Development participants originated in ADNI1 or ADNIGO ($N = 913$, split $85/15$ by participant for training and early stopping/calibration), while ADNI2 ($N = 759$) and ADNI3 ($N = 681$) formed the single-shot held-out confirmation set ($N = 1{{,}}440$; zero ADNI4 records present). A total of $681$ recent/clinical-only participants ($1{{,}}446$ consultations; $0.0\%$ CSF, $1.7\%$ MRI) lacked baseline protocol registry links and were excluded cleanly from both partitions. Table~\ref{{tab:s3_shift}} documents cross-protocol baseline composition and modality availability shifts explaining staging transfer and T4 calibration degradation ($\mathrm{{ECE}} = 0.0741$).

\begin{{table*}}[htbp]
\centering
\footnotesize
\caption{{Demographic, baseline diagnostic mix, and modality availability shift across ADNI enrollment-cohort partitions}}\label{{tab:s3_shift}}
\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep\fill}}lrrrrrrrr}}
\toprule
\textbf{{Partition Slice}} & \textbf{{Subj. (Cons.)}} & \textbf{{Age (yr)}} & \textbf{{Female}} & \textbf{{APOE $\varepsilon4+$}} & \textbf{{CN/MCI/AD \%}} & \textbf{{Baseline MMSE}} & \textbf{{CSF Obs.}} & \textbf{{MRI Obs.}} \\
\midrule
{chr(10).join(sh_rows)}
\botrule
\end{{tabular*}}
\end{{table*}}

\end{{document}}
"""
    OUT.write_text(tex, encoding="utf-8")
    print(f"[SAVED] {OUT}")


if __name__ == "__main__":
    main()
