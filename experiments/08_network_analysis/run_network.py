"""
experiments/08_network_analysis/run_network.py
====================================
Computes strictly aggregate outputs for Step 1 Network Analyses (N1 and N2):
  N1: Diagnostic state-transition network (CN/MCI/AD) on the exact 18,009
      consecutive-visit pairs with valid visit_month from unified_visits_final.parquet:
      - Row-normalized transition matrix P with patient-cluster 95% CIs (B=1,000, seed=42)
      - Stationary distribution pi
      - Expected months to first AD from CN and from MCI (reversions allowed vs disabled)
      - Stratified by APOE e4 carrier status (genotyped only) and interval (<=9 vs >9 mo)
      - 12-month-equivalent matrix P_12m via CTMC matrix logarithm (with embeddability audit)
  N2: Feature-interaction network among all 31 active T4 features (stager_tier_specific_T4_e00f.cbm):
      - Pairwise CatBoost tree interaction strengths, weighted degree, weighted betweenness
      - Louvain community detection stability across 100 seeds (ARI, NMI, Q, K)
      - Comparison against pairwise Spearman |rho| feature network on df_train
      - Stability across 5 independent CatBoost training seeds (42, 101, 202, 303, 404)

Privacy: Outputs ONLY aggregates; zero participant IDs leave experiments/cached_predictions/.
"""

from __future__ import annotations
import json
import sys
import time
import warnings
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Tuple

import networkx as nx
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from scipy import linalg, stats
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

NET_DIR = Path(__file__).resolve().parent
EXP_DIR = NET_DIR.parent
RESULTS_DIR = NET_DIR / "results"
E00F_PARQUET = EXP_DIR / "06_paper_tables_and_audit" / "data" / "unified_visits_final.parquet"
E00F_T4_MODEL = EXP_DIR / "cached_predictions" / "e00f_weights" / "stager_tier_specific_T4_e00f.cbm"

sys.path.insert(0, str(EXP_DIR))

from common.loaders import (
    assert_zero_forbidden,
    get_time_axis_df,
    import_twin_constants,
    load_and_verify_splits,
    load_config,
)
from 06_paper_tables_and_audit.run_all import build_final_feature_tiers

STATES = ["CN", "MCI", "AD"]


# =============================================================================
# N1 HELPERS
# =============================================================================

def stationary_distribution(P: np.ndarray) -> np.ndarray:
    """Compute left eigenvector stationary distribution pi P = pi, sum(pi) = 1."""
    evals, evecs = np.linalg.eig(P.T)
    idx = int(np.argmin(np.abs(evals - 1.0)))
    pi = np.real(evecs[:, idx])
    if pi.sum() < 0:
        pi = -pi
    pi = np.maximum(pi, 0.0)
    s = float(pi.sum())
    return pi / s if s > 0 else np.full(3, np.nan)


def expected_months_to_ad(P: np.ndarray, mean_dt_by_state: np.ndarray, allow_reversions: bool) -> Tuple[float, float, float, float]:
    """
    Absorbing Markov chain hitting times (expected steps & months to first AD from CN and MCI).
    States 0=CN, 1=MCI (transient), 2=AD (absorbing).
    """
    Q = P[:2, :2].copy().astype(float)
    dt_vec = mean_dt_by_state[:2].copy().astype(float)

    if not allow_reversions:
        # Disable MCI -> CN reversion; re-normalize MCI row over remaining mass (MCI->MCI and MCI->AD)
        denom = P[1, 1] + P[1, 2]
        Q[1, 0] = 0.0
        Q[1, 1] = (P[1, 1] / denom) if denom > 1e-12 else 0.0

    I2 = np.eye(2)
    A = I2 - Q
    if np.linalg.cond(A) > 1e12:
        return np.nan, np.nan, np.nan, np.nan
    N_fund = np.linalg.inv(A)
    steps = N_fund @ np.ones(2)
    months = N_fund @ dt_vec
    return float(months[0]), float(months[1]), float(steps[0]), float(steps[1])


def interval_adjusted_12m_matrix(P: np.ndarray, mean_dt: float) -> Tuple[np.ndarray, float, bool]:
    """
    Compute 12-month-equivalent matrix P_12m = expm(12 * Q_gen), where Q_gen = logm(P) / mean_dt
    under a continuous-time homogeneous Markov chain (CTMC) assumption.
    Reports min off-diagonal rate (negative => empirical P is not strictly embeddable) and
    regularizes negative off-diagonals by clipping at 0 and restoring row sums = 0.
    """
    if mean_dt <= 0 or np.any(np.isnan(P)):
        return np.full((3, 3), np.nan), np.nan, False
    L = linalg.logm(P)
    L_real = np.real(L)
    imag_norm = float(np.max(np.abs(np.imag(L))))
    G = L_real / float(mean_dt)
    off_mask = ~np.eye(3, dtype=bool)
    min_offdiag = float(np.min(G[off_mask]))
    embeddable = (min_offdiag >= -1e-6) and (imag_norm < 1e-5)

    G_clean = G.copy()
    G_clean[off_mask] = np.maximum(G_clean[off_mask], 0.0)
    np.fill_diagonal(G_clean, 0.0)
    np.fill_diagonal(G_clean, -G_clean.sum(axis=1))
    P12 = linalg.expm(12.0 * G_clean)
    P12 = P12 / P12.sum(axis=1, keepdims=True)
    return P12, min_offdiag, bool(embeddable)


def compute_n1_stratum(pairs_df: pd.DataFrame, stratum_name: str, n_boot: int = 1000, seed: int = 42) -> dict:
    """Compute exact N1 metrics & patient-cluster bootstrap 95% CIs for one stratum."""
    # Group transitions by subject for fast vectorized bootstrap resampling
    # Vectorize per-subject sufficient stats: counts[s, 3, 3] and dt_sum[s, 3], dt_cnt[s, 3]
    sids = pairs_df["subject_id"].unique()
    sid_idx = {s: i for i, s in enumerate(sids)}
    n_s = len(sids)

    cnt_sub = np.zeros((n_s, 3, 3), dtype=float)
    dt_sum_sub = np.zeros((n_s, 3), dtype=float)
    dt_cnt_sub = np.zeros((n_s, 3), dtype=float)

    s_arr = pairs_df["from_dx"].values.astype(int)
    t_arr = pairs_df["to_dx"].values.astype(int)
    dt_arr = pairs_df["dt"].values.astype(float)
    row_sid = np.array([sid_idx[s] for s in pairs_df["subject_id"].values], dtype=int)

    np.add.at(cnt_sub, (row_sid, s_arr, t_arr), 1.0)
    np.add.at(dt_sum_sub, (row_sid, s_arr), dt_arr)
    np.add.at(dt_cnt_sub, (row_sid, s_arr), 1.0)

    def eval_stats(c_mat: np.ndarray, ds: np.ndarray, dc: np.ndarray):
        rs = c_mat.sum(axis=1, keepdims=True)
        P = np.divide(c_mat, rs, out=np.full_like(c_mat, np.nan), where=rs > 0)
        mean_dt_state = np.divide(ds, dc, out=np.zeros(3), where=dc > 0)
        mean_dt_all = float(ds.sum() / max(dc.sum(), 1.0))
        pi = stationary_distribution(P)
        m_cn_rev, m_mci_rev, st_cn_rev, st_mci_rev = expected_months_to_ad(P, mean_dt_state, allow_reversions=True)
        m_cn_nr, m_mci_nr, st_cn_nr, st_mci_nr = expected_months_to_ad(P, mean_dt_state, allow_reversions=False)
        P12, min_off, emb = interval_adjusted_12m_matrix(P, mean_dt_all)
        return {
            "P": P, "pi": pi, "mean_dt_all": mean_dt_all, "mean_dt_state": mean_dt_state,
            "m_cn_rev": m_cn_rev, "m_mci_rev": m_mci_rev, "st_cn_rev": st_cn_rev, "st_mci_rev": st_mci_rev,
            "m_cn_nr": m_cn_nr, "m_mci_nr": m_mci_nr, "st_cn_nr": st_cn_nr, "st_mci_nr": st_mci_nr,
            "P12": P12, "min_offdiag_rate": min_off, "embeddable": emb,
        }

    pt_cnt = cnt_sub.sum(axis=0)
    pt = eval_stats(pt_cnt, dt_sum_sub.sum(axis=0), dt_cnt_sub.sum(axis=0))

    # Patient-cluster bootstrap
    rng = np.random.default_rng(seed)
    b_P = np.full((n_boot, 3, 3), np.nan)
    b_P12 = np.full((n_boot, 3, 3), np.nan)
    b_pi = np.full((n_boot, 3), np.nan)
    b_ht = np.full((n_boot, 4), np.nan)  # cn_rev, mci_rev, cn_nr, mci_nr

    for b in range(n_boot):
        pick = rng.integers(0, n_s, size=n_s)
        c_b = cnt_sub[pick].sum(axis=0)
        ds_b = dt_sum_sub[pick].sum(axis=0)
        dc_b = dt_cnt_sub[pick].sum(axis=0)
        if np.any(c_b.sum(axis=1) == 0):
            continue
        rb = eval_stats(c_b, ds_b, dc_b)
        b_P[b] = rb["P"]
        b_P12[b] = rb["P12"]
        b_pi[b] = rb["pi"]
        b_ht[b] = [rb["m_cn_rev"], rb["m_mci_rev"], rb["m_cn_nr"], rb["m_mci_nr"]]

    def ci_2d(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        lo = np.nanpercentile(arr, 2.5, axis=0)
        hi = np.nanpercentile(arr, 97.5, axis=0)
        return lo, hi

    P_lo, P_hi = ci_2d(b_P)
    P12_lo, P12_hi = ci_2d(b_P12)
    pi_lo, pi_hi = ci_2d(b_pi)
    ht_lo, ht_hi = ci_2d(b_ht)

    return {
        "stratum": stratum_name,
        "n_pairs": int(len(pairs_df)),
        "n_subjects": int(n_s),
        "raw_counts": pt_cnt,
        "pt": pt,
        "P_lo": P_lo, "P_hi": P_hi,
        "P12_lo": P12_lo, "P12_hi": P12_hi,
        "pi_lo": pi_lo, "pi_hi": pi_hi,
        "ht_lo": ht_lo, "ht_hi": ht_hi,
    }


def run_n1(cfg: dict) -> dict:
    print("\n[N1] Computing Diagnostic State-Transition Network (18,009 consecutive pairs) ...")
    seed = int(cfg["seed"])
    n_boot = int(cfg["n_bootstrap"])

    df_raw = pd.read_parquet(E00F_PARQUET)
    df = get_time_axis_df(df_raw)
    df_valid = df[df["visit_month"].notna()].sort_values(["subject_id", "visit_month"]).copy()

    df_valid["next_dx"] = df_valid.groupby("subject_id")["DX_label"].shift(-1)
    df_valid["next_month"] = df_valid.groupby("subject_id")["visit_month"].shift(-1)
    pairs = df_valid[df_valid["next_dx"].notna()].copy()
    pairs["from_dx"] = pairs["DX_label"].astype(int)
    pairs["to_dx"] = pairs["next_dx"].astype(int)
    pairs["dt"] = pairs["next_month"].astype(float) - pairs["visit_month"].astype(float)
    pairs = pairs[["subject_id", "from_dx", "to_dx", "dt", "apoe4_count"]].reset_index(drop=True)

    assert len(pairs) == 18009, f"Expected 18,009 consecutive-visit pairs, got {len(pairs)}"
    print(f"  Verified exact pairs = {len(pairs):,} across {pairs['subject_id'].nunique():,} participants.")

    strata = [
        ("Overall", pairs),
        ("APOE_e4_noncarrier (e4=0, genotyped)", pairs[pairs["apoe4_count"] == 0]),
        ("APOE_e4_carrier (e4>=1, genotyped)", pairs[pairs["apoe4_count"] >= 1]),
        ("Interval_le_9mo", pairs[pairs["dt"] <= 9.0]),
        ("Interval_gt_9mo", pairs[pairs["dt"] > 9.0]),
    ]

    trans_rows, summary_rows = [], []
    all_out = {}
    for sname, sdf in strata:
        res = compute_n1_stratum(sdf, sname, n_boot=n_boot, seed=seed)
        all_out[sname] = res
        pt = res["pt"]
        for i, fi in enumerate(STATES):
            for j, tj in enumerate(STATES):
                trans_rows.append({
                    "stratum": sname, "n_pairs": res["n_pairs"], "n_subjects": res["n_subjects"],
                    "mean_dt_months": round(pt["mean_dt_all"], 3),
                    "from_state": fi, "to_state": tj,
                    "count": int(res["raw_counts"][i, j]),
                    "row_prob": round(float(pt["P"][i, j]), 4),
                    "prob_ci_lo": round(float(res["P_lo"][i, j]), 4),
                    "prob_ci_hi": round(float(res["P_hi"][i, j]), 4),
                    "p12m_prob": round(float(pt["P12"][i, j]), 4),
                    "p12m_ci_lo": round(float(res["P12_lo"][i, j]), 4),
                    "p12m_ci_hi": round(float(res["P12_hi"][i, j]), 4),
                })

        summary_rows.append({
            "stratum": sname, "n_pairs": res["n_pairs"], "n_subjects": res["n_subjects"],
            "mean_dt_months": round(pt["mean_dt_all"], 3),
            "pi_CN": round(float(pt["pi"][0]), 4), "pi_CN_ci": f"[{res['pi_lo'][0]:.4f}, {res['pi_hi'][0]:.4f}]",
            "pi_MCI": round(float(pt["pi"][1]), 4), "pi_MCI_ci": f"[{res['pi_lo'][1]:.4f}, {res['pi_hi'][1]:.4f}]",
            "pi_AD": round(float(pt["pi"][2]), 4), "pi_AD_ci": f"[{res['pi_lo'][2]:.4f}, {res['pi_hi'][2]:.4f}]",
            "months_to_AD_from_CN_rev_allowed": round(pt["m_cn_rev"], 2),
            "months_to_AD_from_CN_rev_ci": f"[{res['ht_lo'][0]:.2f}, {res['ht_hi'][0]:.2f}]",
            "months_to_AD_from_MCI_rev_allowed": round(pt["m_mci_rev"], 2),
            "months_to_AD_from_MCI_rev_ci": f"[{res['ht_lo'][1]:.2f}, {res['ht_hi'][1]:.2f}]",
            "months_to_AD_from_CN_no_rev": round(pt["m_cn_nr"], 2),
            "months_to_AD_from_CN_no_rev_ci": f"[{res['ht_lo'][2]:.2f}, {res['ht_hi'][2]:.2f}]",
            "months_to_AD_from_MCI_no_rev": round(pt["m_mci_nr"], 2),
            "months_to_AD_from_MCI_no_rev_ci": f"[{res['ht_lo'][3]:.2f}, {res['ht_hi'][3]:.2f}]",
            "steps_CN_rev": round(pt["st_cn_rev"], 2), "steps_MCI_rev": round(pt["st_mci_rev"], 2),
            "steps_CN_no_rev": round(pt["st_cn_nr"], 2), "steps_MCI_no_rev": round(pt["st_mci_nr"], 2),
            "ctmc_min_offdiag_rate": round(float(pt["min_offdiag_rate"]), 6),
            "ctmc_strictly_embeddable": bool(pt["embeddable"]),
        })
        print(f"  {sname:<38} | N={res['n_pairs']:5d} ({res['n_subjects']:4d} subj) | "
              f"CN->AD={pt['m_cn_rev']:.1f}m (norev {pt['m_cn_nr']:.1f}m) | MCI->AD={pt['m_mci_rev']:.1f}m (norev {pt['m_mci_nr']:.1f}m) | emb={pt['embeddable']}")

    pd.DataFrame(trans_rows).to_csv(RESULTS_DIR / "n1_transition_matrices.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(RESULTS_DIR / "n1_summary_metrics.csv", index=False)
    return {"summary": summary_rows, "strata": all_out}


# =============================================================================
# N2 HELPERS
# =============================================================================

def extract_catboost_interaction_matrix(clf: CatBoostClassifier, feat_names: List[str]) -> np.ndarray:
    """Return symmetric F x F pairwise interaction matrix from CatBoost oblivious trees."""
    F = len(feat_names)
    inter = clf.get_feature_importance(type="Interaction")
    M = np.zeros((F, F), dtype=float)
    for row in inter:
        i, j, val = int(row[0]), int(row[1]), float(row[2])
        M[i, j] += val
        M[j, i] += val
    return M


def run_n2(cfg: dict) -> dict:
    print("\n[N2] Computing 31-Feature Interaction Network, Louvain Stability (100 seeds), Spearman & 5-Seed Retrain Stability ...")
    seed = int(cfg["seed"])
    orig_tiers, FORBIDDEN, _, _ = import_twin_constants(cfg)
    final_tiers = build_final_feature_tiers(orig_tiers)
    t4_cols = [c if c != "MMSCORE" else "MMSE" for c in final_tiers["T4"]]
    assert len(t4_cols) == 31, f"Expected 31 T4 features, got {len(t4_cols)}"
    assert_zero_forbidden(t4_cols, FORBIDDEN, "N2 T4")

    # 1. Load primary E00f tier-specific T4 model (seed=42)
    clf_main = CatBoostClassifier()
    clf_main.load_model(str(E00F_T4_MODEL))
    f_names = list(clf_main.feature_names_)
    assert f_names == t4_cols, "T4 model feature names mismatch!"
    F = len(f_names)
    M_main = extract_catboost_interaction_matrix(clf_main, f_names)

    # Save 31x31 matrix cleanly
    pd.DataFrame(M_main, index=f_names, columns=f_names).to_csv(RESULTS_DIR / "n2_interaction_matrix_31x31.csv")

    # Build NetworkX weighted graph (edges > 0)
    G = nx.Graph()
    for c in f_names:
        G.add_node(c)
    edge_rows = []
    iu, ju = np.triu_indices(F, k=1)
    for i, j in zip(iu, ju):
        w = float(M_main[i, j])
        edge_rows.append({"feature_1": f_names[i], "feature_2": f_names[j], "interaction_strength": w})
        if w > 0:
            G.add_edge(f_names[i], f_names[j], weight=w, distance=1.0 / (w + 1e-9))

    edges_df = pd.DataFrame(edge_rows).sort_values("interaction_strength", ascending=False).reset_index(drop=True)
    edges_df.to_csv(RESULTS_DIR / "n2_all_edges_ranked.csv", index=False)

    # Weighted degree & weighted betweenness
    w_deg = dict(G.degree(weight="weight"))
    tot_w = sum(w_deg.values())
    w_betw = nx.betweenness_centrality(G, weight="distance", normalized=True)

    # 2. Louvain communities across 100 seeds
    partitions = []
    mods = []
    n_comms = []
    for l_seed in range(100):
        comms = nx.community.louvain_communities(G, weight="weight", seed=l_seed)
        part = np.zeros(F, dtype=int)
        for cid, nodes in enumerate(sorted(comms, key=lambda s: sorted(s)[0])):
            for n in nodes:
                part[f_names.index(n)] = cid
        partitions.append(part)
        mods.append(float(nx.community.modularity(G, comms, weight="weight")))
        n_comms.append(len(comms))

    ari_pairs = [adjusted_rand_score(partitions[a], partitions[b]) for a, b in combinations(range(100), 2)]
    nmi_pairs = [normalized_mutual_info_score(partitions[a], partitions[b]) for a, b in combinations(range(100), 2)]
    # Consensus community = most representative seed partition (highest mean ARI to all 100)
    mean_ari_each = [float(np.mean([adjusted_rand_score(partitions[i], partitions[j]) for j in range(100) if j != i])) for i in range(100)]
    best_idx = int(np.argmax(mean_ari_each))
    consensus_part = partitions[best_idx]

    # 3. Spearman correlation network on df_train
    df_raw = pd.read_parquet(E00F_PARQUET)
    if "MMSCORE" in df_raw.columns:
        df_raw["MMSE"] = df_raw["MMSCORE"].fillna(df_raw["MMSE"])
        df_raw = df_raw.drop(columns=["MMSCORE"])
    df_time = get_time_axis_df(df_raw)
    splits, _ = load_and_verify_splits(cfg)
    df_tr = df_time[df_time["subject_id"].isin(splits["train"])].copy()
    df_va = df_time[df_time["subject_id"].isin(splits["val"])].copy()

    corr_mat = df_tr[f_names].astype(float).corr(method="spearman").fillna(0.0).abs().to_numpy().copy()
    np.fill_diagonal(corr_mat, 0.0)
    pd.DataFrame(corr_mat, index=f_names, columns=f_names).to_csv(RESULTS_DIR / "n2_spearman_abs_matrix_31x31.csv")

    v_inter = M_main[iu, ju]
    v_spear = corr_mat[iu, ju]
    sp_net_rho, sp_net_p = stats.spearmanr(v_inter, v_spear)
    pe_net_r, pe_net_p = stats.pearsonr(v_inter, v_spear)

    G_sp = nx.Graph()
    for c in f_names:
        G_sp.add_node(c)
    for i, j in zip(iu, ju):
        if corr_mat[i, j] > 0:
            G_sp.add_edge(f_names[i], f_names[j], weight=float(corr_mat[i, j]))
    sp_comms = nx.community.louvain_communities(G_sp, weight="weight", seed=42)
    sp_part = np.zeros(F, dtype=int)
    for cid, nodes in enumerate(sorted(sp_comms, key=lambda s: sorted(s)[0])):
        for n in nodes:
            sp_part[f_names.index(n)] = cid
    ari_vs_spearman = float(adjusted_rand_score(consensus_part, sp_part))

    top10_inter = set((edges_df.iloc[k]["feature_1"], edges_df.iloc[k]["feature_2"]) for k in range(10))
    sp_edges_df = pd.DataFrame(
        [{"feature_1": f_names[i], "feature_2": f_names[j], "abs_spearman": float(corr_mat[i, j])} for i, j in zip(iu, ju)]
    ).sort_values("abs_spearman", ascending=False).reset_index(drop=True)
    top10_spear = set(tuple(sorted((sp_edges_df.iloc[k]["feature_1"], sp_edges_df.iloc[k]["feature_2"]))) for k in range(10))
    top10_inter_sorted = set(tuple(sorted(e)) for e in top10_inter)
    top10_jacc_vs_spear = len(top10_inter_sorted & top10_spear) / max(len(top10_inter_sorted | top10_spear), 1)

    # 4. 5-Seed CatBoost retraining for interaction extraction stability
    vc_tr = df_tr.groupby("subject_id")["visit_month"].count().rename("n_v")
    tr_w = df_tr.merge(vc_tr, on="subject_id", how="left")
    w_tr = (1.0 / tr_w["n_v"].clip(lower=1)).values
    X_tr = pd.DataFrame({c: tr_w[c] for c in f_names}).astype(float)
    X_va = pd.DataFrame({c: df_va[c] for c in f_names}).astype(float)
    y_tr, y_va = tr_w["DX_label"].values, df_va["DX_label"].values

    model_seeds = [42, 101, 202, 303, 404]
    seed_vecs = {}
    seed_top10 = {}
    for ms in model_seeds:
        if ms == 42:
            M_s = M_main
        else:
            clf_s = CatBoostClassifier(
                iterations=600, depth=6, learning_rate=0.05,
                loss_function="MultiClass", eval_metric="Accuracy",
                class_weights=[1.0, 1.5, 2.0], random_seed=ms,
                verbose=0, early_stopping_rounds=50, use_best_model=True,
            )
            clf_s.fit(Pool(X_tr, label=y_tr, weight=w_tr), eval_set=Pool(X_va, label=y_va), verbose=False)
            M_s = extract_catboost_interaction_matrix(clf_s, f_names)
        vec = M_s[iu, ju]
        seed_vecs[ms] = vec
        top_idx = np.argsort(vec)[::-1][:10]
        seed_top10[ms] = set(tuple(sorted((f_names[iu[k]], f_names[ju[k]]))) for k in top_idx)

    pair_rhos, pair_jaccs = [], []
    for a, b in combinations(model_seeds, 2):
        r_ab, _ = stats.spearmanr(seed_vecs[a], seed_vecs[b])
        pair_rhos.append(float(r_ab))
        ja_ab = len(seed_top10[a] & seed_top10[b]) / max(len(seed_top10[a] | seed_top10[b]), 1)
        pair_jaccs.append(float(ja_ab))

    edge_freq = {}
    for ms in model_seeds:
        for e in seed_top10[ms]:
            edge_freq[e] = edge_freq.get(e, 0) + 1
    top_edge_stab_rows = [
        {"edge": f"{e[0]} -- {e[1]}", "count_in_top10_out_of_5": cnt, "in_primary_seed42_top10": e in seed_top10[42]}
        for e, cnt in sorted(edge_freq.items(), key=lambda x: (-x[1], x[0]))
    ]
    pd.DataFrame(top_edge_stab_rows).to_csv(RESULTS_DIR / "n2_top10_edge_5seed_stability.csv", index=False)

    # Save node centrality + consensus community table
    node_rows = []
    for idx, c in enumerate(f_names):
        node_rows.append({
            "feature": c,
            "weighted_degree": round(float(w_deg[c]), 4),
            "degree_share_pct": round(float(w_deg[c] / max(tot_w, 1e-9) * 100), 2),
            "weighted_betweenness": round(float(w_betw[c]), 4),
            "consensus_louvain_comm": int(consensus_part[idx]),
            "spearman_louvain_comm": int(sp_part[idx]),
        })
    pd.DataFrame(node_rows).sort_values("weighted_degree", ascending=False).to_csv(RESULTS_DIR / "n2_node_metrics.csv", index=False)

    n2_summary = {
        "n_features": F,
        "n_nonzero_edges": int(G.number_of_edges()),
        "louvain_100seeds_k_min_med_max": [int(min(n_comms)), float(np.median(n_comms)), int(max(n_comms))],
        "louvain_100seeds_modularity_mean_sd": [round(float(np.mean(mods)), 4), round(float(np.std(mods)), 4)],
        "louvain_100seeds_pairwise_ari_mean_sd_min": [round(float(np.mean(ari_pairs)), 4), round(float(np.std(ari_pairs)), 4), round(float(np.min(ari_pairs)), 4)],
        "louvain_100seeds_pairwise_nmi_mean_sd_min": [round(float(np.mean(nmi_pairs)), 4), round(float(np.std(nmi_pairs)), 4), round(float(np.min(nmi_pairs)), 4)],
        "vs_spearman_edge_spearman_rho": round(float(sp_net_rho), 4),
        "vs_spearman_edge_spearman_p": float(sp_net_p),
        "vs_spearman_edge_pearson_r": round(float(pe_net_r), 4),
        "vs_spearman_community_ari": round(ari_vs_spearman, 4),
        "vs_spearman_top10_jaccard": round(float(top10_jacc_vs_spear), 4),
        "5seed_edge_spearman_mean_min_max": [round(float(np.mean(pair_rhos)), 4), round(float(np.min(pair_rhos)), 4), round(float(np.max(pair_rhos)), 4)],
        "5seed_top10_jaccard_mean_min_max": [round(float(np.mean(pair_jaccs)), 4), round(float(np.min(pair_jaccs)), 4), round(float(np.max(pair_jaccs)), 4)],
        "5seed_top10_union_size": len(edge_freq),
        "5seed_edges_in_all_5_of_5": sum(1 for v in edge_freq.values() if v == 5),
        "5seed_edges_in_at_least_3_of_5": sum(1 for v in edge_freq.values() if v >= 3),
    }
    print(f"  Louvain 100-seed ARI={n2_summary['louvain_100seeds_pairwise_ari_mean_sd_min'][0]:.4f} (min={n2_summary['louvain_100seeds_pairwise_ari_mean_sd_min'][2]:.4f}), "
          f"K={n2_summary['louvain_100seeds_k_min_med_max']}, Q={n2_summary['louvain_100seeds_modularity_mean_sd'][0]:.4f}")
    print(f"  vs Spearman: edge_rho={n2_summary['vs_spearman_edge_spearman_rho']:.4f}, comm_ARI={ari_vs_spearman:.4f}, top10_Jacc={top10_jacc_vs_spear:.4f}")
    print(f"  5-seed stability: edge_rho={n2_summary['5seed_edge_spearman_mean_min_max']}, top10_Jacc={n2_summary['5seed_top10_jaccard_mean_min_max']}, 5/5 edges={n2_summary['5seed_edges_in_all_5_of_5']}")
    return n2_summary


def main():
    t0 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_config()

    n1_out = run_n1(cfg)
    n2_summary = run_n2(cfg)

    with open(RESULTS_DIR / "network_summary.json", "w", encoding="utf-8") as f:
        json.dump({"n1_summary": n1_out["summary"], "n2_summary": n2_summary}, f, indent=2)

    print(f"\n[FINISHED 08_network_analysis] Elapsed: {time.time() - t0:.2f}s. Saved in {RESULTS_DIR}")


if __name__ == "__main__":
    main()
