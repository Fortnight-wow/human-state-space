#!/usr/bin/env python3
"""
Stage 2: Empirical Entropy Cascade, Autoregressive Upper Bounds, Deterministic
Information Bottleneck, and Encoding-Invariance Analysis on India TUS 2024.

Input:
  - /Users/acads/Downloads/Research/data/processed/india_tus2024_harmonized.csv.gz
  - /Users/acads/Downloads/Research/data/processed/india_tus2024_meta.json

Outputs (written to /Users/acads/Downloads/Research/results/stage2/):
  - stage2_results.json         : All measured metrics, CIs, and diagnostics
  - marginal_descriptives.csv   : Per-attribute cardinalities, H_max, H_w, efficiency
  - chow_liu_edges.csv          : All 25 weighted Chow-Liu MST edges and MI (bits)
  - autoregressive_steps.csv    : Per-variable conditional cross-entropy (CL vs AR)
  - ib_dib_curve.csv            : Out-of-sample DIB frontier on Y_arch (K=10)
  - ib_dib_dom_curve.csv        : Out-of-sample DIB frontier on Y_dom (rule-based)
  - ib_greedy_curve.csv         : Greedy MI forward attribute-selection curve
  - encoding_invariance.csv     : Coarsened vs Baseline vs Refined entropy & IB metrics
  - archetypes_summary.csv      : Survey-weighted profiles of the K=10 daily archetypes

Notes on methodological honesty:
  - Uses ONLY the 26 observed X attributes and observed diaries from India TUS 2024.
  - Does NOT reproduce or invent Table 2 (58-attribute taxonomy / feasibility rules)
    from human_state_space_paper.pdf, nor ATUS cross-country replication.
  - Autoregressive estimators are Factorized Autoregressive Conditional Models
    (AR-Logit and AR-MLP), NOT Germain et al.'s MADE masked autoencoder.
"""

import json
import math
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import minimum_spanning_tree
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder

SEED = 2026
N_BOOT = 200
DATA_PATH = Path("/Users/acads/Downloads/Research/data/processed/india_tus2024_harmonized.csv.gz")
META_PATH = Path("/Users/acads/Downloads/Research/data/processed/india_tus2024_meta.json")
OUT_DIR = Path("/Users/acads/Downloads/Research/results/stage2")

Y_COLS = [
    "y1_employment",
    "y2_own_use_goods",
    "y3_unpaid_domestic",
    "y4_unpaid_care",
    "y5_volunteer_trainee",
    "y6_learning",
    "y7_socializing_comm",
    "y8_culture_leisure",
    "y9_self_care",
]

Y_SHORT = [
    "Employment",
    "Own-use goods",
    "Unpaid domestic",
    "Unpaid care",
    "Volunteer/trainee",
    "Learning",
    "Socializing/comm",
    "Culture/leisure",
    "Self-care",
]


# ==============================================================================
# 1. INFORMATION-THEORETIC & SURVEY-WEIGHTED HELPERS
# ==============================================================================
def assert_no_split_leakage(ids_tr: np.ndarray, ids_te: np.ndarray, label: str) -> None:
    """Assert zero cluster, household, or respondent IDs cross a split boundary."""
    overlap = len(set(np.asarray(ids_tr).tolist()) & set(np.asarray(ids_te).tolist()))
    assert overlap == 0, f"SPLIT LEAKAGE DETECTED for {label}: {overlap} overlapping IDs!"


def kish_neff(w: np.ndarray) -> float:
    s = float(np.sum(w))
    return (s * s) / float(np.sum(w * w))


def weighted_entropy_bits(codes: np.ndarray, w_norm: np.ndarray) -> float:
    _, inv = np.unique(codes, return_inverse=True)
    p = np.bincount(inv, weights=w_norm)
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def weighted_mi_bits(c1: np.ndarray, c2: np.ndarray, w_norm: np.ndarray, k1: int, k2: int) -> float:
    """Exact survey-weighted pairwise mutual information I_w(X1; X2) in bits."""
    joint = np.bincount(c1 * k2 + c2, weights=w_norm, minlength=k1 * k2).reshape(k1, k2)
    p1 = joint.sum(axis=1, keepdims=True)
    p2 = joint.sum(axis=0, keepdims=True)
    nz = joint > 0
    denom = p1 @ p2
    return float(np.sum(joint[nz] * np.log2(joint[nz] / denom[nz])))


def fsu_cluster_bootstrap_ci(
    losses: np.ndarray,
    w_raw: np.ndarray,
    fsu_codes: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> Dict[str, float]:
    """
    Compute weighted mean and 200-replicate FSU-cluster bootstrap 95% CI
    for any per-respondent metric vector `losses`.
    """
    w_norm = w_raw / np.sum(w_raw)
    point = float(np.sum(w_norm * losses))

    # Aggregate numerator (sum w_i * loss_i) and denominator (sum w_i) by FSU
    _, fsu_idx = np.unique(fsu_codes, return_inverse=True)
    n_fsu = int(fsu_idx.max()) + 1
    fsu_w = np.bincount(fsu_idx, weights=w_raw, minlength=n_fsu)
    fsu_wl = np.bincount(fsu_idx, weights=w_raw * losses, minlength=n_fsu)

    rng = np.random.default_rng(seed)
    idx_mat = rng.integers(0, n_fsu, size=(n_boot, n_fsu))
    boot_vals = fsu_wl[idx_mat].sum(axis=1) / fsu_w[idx_mat].sum(axis=1)
    lo, hi = np.percentile(boot_vals, [2.5, 97.5])
    se = float(np.std(boot_vals, ddof=1))
    return {
        "estimate": point,
        "se": se,
        "ci_low": float(lo),
        "ci_high": float(hi),
    }


def fsu_cluster_bootstrap_fn(
    fsu_codes: np.ndarray,
    stat_fn,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> Dict[str, float]:
    """Generic FSU-cluster bootstrap for non-linear statistics (e.g. I(T;Y), R^2)."""
    _, fsu_idx = np.unique(fsu_codes, return_inverse=True)
    n_fsu = int(fsu_idx.max()) + 1
    groups = [np.where(fsu_idx == g)[0] for g in range(n_fsu)]
    point = float(stat_fn(np.arange(len(fsu_codes))))
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        picked = rng.integers(0, n_fsu, size=n_fsu)
        idx = np.concatenate([groups[g] for g in picked])
        vals[b] = float(stat_fn(idx))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {
        "estimate": point,
        "se": float(np.std(vals, ddof=1)),
        "ci_low": float(lo),
        "ci_high": float(hi),
    }


def make_fsu_stratified_split(
    df: pd.DataFrame,
    fsu_col_vals: np.ndarray,
    test_frac: float = 0.20,
    seed: int = SEED,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Deterministic 80/20 split by FSU cluster, stratified by (state, sector),
    preventing household and village/block leakage between train and holdout.
    """
    fsu_df = pd.DataFrame({
        "fsu": fsu_col_vals,
        "stratum": df["x_state_code"].astype(str) + "_" + df["x_sector_code"].astype(str),
    }).drop_duplicates("fsu").sort_values("fsu").reset_index(drop=True)

    rng = np.random.default_rng(seed)
    test_fsus = set()
    for _, grp in fsu_df.groupby("stratum", sort=True):
        fsus = grp["fsu"].to_numpy().copy()
        rng.shuffle(fsus)
        n_test = max(1, int(round(len(fsus) * test_frac))) if len(fsus) >= 2 else 0
        test_fsus.update(fsus[:n_test].tolist())

    is_test = pd.Series(fsu_col_vals).isin(test_fsus).to_numpy()
    assert_no_split_leakage(fsu_col_vals[~is_test], fsu_col_vals[is_test], "India_FSU_train_test")
    return ~is_test, is_test


# ==============================================================================
# 2. ENCODING BUILDERS (OBSERVED BASELINE, COARSENED, REFINED)
# ==============================================================================
MACRO_ZONE_MAP: Dict[str, str] = {
    # North
    "01": "North", "02": "North", "03": "North", "04": "North",
    "05": "North", "06": "North", "07": "North", "08": "North", "37": "North",
    # Central
    "09": "Central", "22": "Central", "23": "Central",
    # East
    "10": "East", "19": "East", "20": "East", "21": "East",
    # Northeast
    "11": "Northeast", "12": "Northeast", "13": "Northeast", "14": "Northeast",
    "15": "Northeast", "16": "Northeast", "17": "Northeast", "18": "Northeast",
    # West
    "24": "West", "25": "West", "27": "West", "30": "West",
    # South + Islands
    "28": "South", "29": "South", "31": "South", "32": "South",
    "33": "South", "34": "South", "35": "South", "36": "South",
}


def build_coarsened_X(X_base: pd.DataFrame) -> pd.DataFrame:
    """Coarsen observed 26 attributes strictly by deterministic aggregation."""
    Xc = pd.DataFrame(index=X_base.index)
    Xc["x_age_coarse"] = X_base["x_age_band"].replace({
        "6-12": "youth_6_17", "13-17": "youth_6_17",
        "18-25": "adult_18_64", "26-44": "adult_18_64", "45-64": "adult_18_64",
        "65+": "senior_65p",
    })
    Xc["x_sex_code"] = X_base["x_sex_code"]
    Xc["x_sector_code"] = X_base["x_sector_code"]
    Xc["x_macro_zone"] = X_base["x_state_code"].map(MACRO_ZONE_MAP).fillna("Other")
    Xc["x_social_group_code"] = X_base["x_social_group_code"]
    Xc["x_religion_coarse"] = X_base["x_religion_code"].where(
        X_base["x_religion_code"].isin(["1", "2", "3"]), "other"
    )
    Xc["x_marital_coarse"] = X_base["x_marital_code"].replace({
        "3": "wid_div_sep", "4": "wid_div_sep",
    })
    Xc["x_edu_coarse"] = X_base["x_education_code"].replace({
        "01": "not_lit",
        "02": "below_sec", "03": "below_sec", "04": "below_sec",
        "05": "sec_hs_dip", "06": "sec_hs_dip", "07": "sec_hs_dip", "08": "sec_hs_dip",
        "10": "grad_plus", "11": "grad_plus", "12": "grad_plus",
    })
    Xc["x_emp_coarse"] = X_base["x_employment_code"].replace({
        "11": "self_emp", "12": "self_emp", "21": "self_emp",
        "31": "salaried_casual", "41": "salaried_casual", "51": "salaried_casual",
        "81": "unemployed",
        "91": "student",
        "92": "domestic", "93": "domestic",
        "94": "other_nlf", "95": "other_nlf", "97": "other_nlf",
    })
    nic_num = pd.to_numeric(X_base["x_nic_2digit_code"], errors="coerce")
    Xc["x_nic_coarse"] = np.where(
        nic_num.isna(), "not_working",
        np.where(nic_num <= 9, "primary",
                 np.where(nic_num <= 43, "secondary", "tertiary")),
    )
    Xc["x_relation_coarse"] = X_base["x_relation_head_code"].replace({
        "1": "head", "2": "spouse",
        "3": "child", "4": "child", "5": "child",
        "6": "other_rel", "7": "other_rel", "8": "other_rel", "9": "other_rel",
    })
    Xc["x_hh_size_coarse"] = X_base["x_hh_size_band"].replace({
        "1": "small_1_2", "2": "small_1_2",
        "3-4": "mid_3_4",
        "5-6": "large_5p", "7+": "large_5p",
    })
    Xc["x_umpce_coarse"] = X_base["x_umpce_quintile"].replace({
        "Q1_Lowest": "bottom_40", "Q2": "bottom_40",
        "Q3": "middle_20",
        "Q4": "top_40", "Q5_Highest": "top_40",
    })
    Xc["x_land_coarse"] = X_base["x_land_possessed_code"].replace({
        "99": "none",
        "01": "marginal", "02": "marginal", "03": "marginal",
        "04": "small", "05": "small",
        "06": "med_large", "07": "med_large", "08": "med_large",
        "10": "med_large", "11": "med_large", "12": "med_large",
    })
    Xc["x_fuel_coarse"] = X_base["x_cooking_fuel_code"].replace({
        "02": "clean", "03": "clean", "07": "clean", "08": "clean", "11": "clean",
        "01": "solid_kerosene", "04": "solid_kerosene", "05": "solid_kerosene",
        "06": "solid_kerosene", "10": "solid_kerosene",
        "12": "none_other", "19": "none_other",
    })
    Xc["x_light_coarse"] = np.where(X_base["x_lighting_fuel_code"] == "1", "electric", "non_electric")
    Xc["x_clothes_washing_code"] = X_base["x_clothes_washing_code"]
    Xc["x_floor_sweeping_code"] = X_base["x_floor_sweeping_code"]
    Xc["x_dwelling_unit_code"] = X_base["x_dwelling_unit_code"]
    Xc["x_dwelling_structure_code"] = X_base["x_dwelling_structure_code"]
    Xc["x_special_care_need_code"] = X_base["x_special_care_need_code"]
    Xc["x_caregiver_avail_code"] = X_base["x_caregiver_avail_code"]
    Xc["x_diary_weekend"] = np.where(X_base["x_diary_day_code"].isin(["6", "7"]), "weekend", "weekday")
    Xc["x_type_of_day_code"] = X_base["x_type_of_day_code"]
    return Xc


def weighted_quantile_edges(values: np.ndarray, weights: np.ndarray, q: int = 20) -> np.ndarray:
    """Compute strictly train-weighted quantile interior edges for discretizing continuous UMPCE."""
    v = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    valid = np.isfinite(v) & (v >= 0) & np.isfinite(w) & (w > 0)
    v, w = v[valid], w[valid]
    order = np.argsort(v, kind="mergesort")
    v, w = v[order], w[order]
    cdf = (np.cumsum(w) - 0.5 * w) / np.sum(w)
    probs = np.linspace(0.0, 1.0, q + 1)[1:-1]
    return np.interp(probs, cdf, v)


def build_refined_X(
    df_full: pd.DataFrame,
    X_base: pd.DataFrame,
    is_tr: np.ndarray,
) -> pd.DataFrame:
    """
    True raw-bin encoding refinement (no tautological deterministic cross-products):
      - Single-year Age (6..84, 85+) replacing coarse x_age_band
      - Exact Household_Size (1..14, 15+) replacing x_hh_size_band
      - 20 weighted UMPCE ventiles computed strictly on training weights replacing x_umpce_quintile
      - Unique national district ID (state_district) replacing nested state + district + nss_region
    """
    Xr = X_base.copy()
    age_num = pd.to_numeric(df_full["aux_age_years"], errors="coerce").fillna(-1).round().astype(int)
    Xr["x_age_single"] = np.where(age_num >= 85, "85p", np.where(age_num >= 6, age_num.astype(str), "__NA__"))
    hsz_num = pd.to_numeric(df_full["aux_hh_size_int"], errors="coerce").fillna(-1).round().astype(int)
    Xr["x_hh_size_exact"] = np.where(hsz_num >= 15, "15p", np.where(hsz_num >= 1, hsz_num.astype(str), "__NA__"))

    umpce_val = pd.to_numeric(df_full["aux_umpce_val"], errors="coerce").to_numpy(dtype=np.float64)
    w_raw = pd.to_numeric(df_full["w_raw"], errors="coerce").to_numpy(dtype=np.float64)
    edges = weighted_quantile_edges(umpce_val[is_tr], w_raw[is_tr], q=20)
    v_bins = np.searchsorted(edges, np.where(np.isfinite(umpce_val), umpce_val, -1.0), side="right") + 1
    Xr["x_umpce_ventile"] = [f"V{int(b):02d}" for b in v_bins]

    Xr["x_nat_district"] = X_base["x_state_code"] + "_" + X_base["x_district_code"]
    Xr = Xr.drop(columns=[
        "x_age_band", "x_hh_size_band", "x_umpce_quintile",
        "x_state_code", "x_nss_region_code", "x_district_code",
    ])
    return Xr


# ==============================================================================
# 3. INTEGER ENCODING & CHOW-LIU TREE DENSITY ESTIMATOR
# ==============================================================================
def integerize_dataframe(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    reserve_unk: bool = True,
) -> Tuple[np.ndarray, np.ndarray, List[str], List[int]]:
    """Map categorical DataFrames onto contiguous integer codes 0..k_j-1 built strictly from X_train (+ explicit __UNK__ slot)."""
    cols = list(X_train.columns)
    n_tr, n_te = len(X_train), len(X_test)
    tr_int = np.empty((n_tr, len(cols)), dtype=np.int32)
    te_int = np.empty((n_te, len(cols)), dtype=np.int32)
    cards: List[int] = []
    for j, c in enumerate(cols):
        cats = pd.Index(sorted(X_train[c].unique()))
        mapping = {val: idx for idx, val in enumerate(cats)}
        unk_idx = len(cats)
        tr_int[:, j] = X_train[c].map(mapping).to_numpy(dtype=np.int32)
        if n_te > 0:
            te_int[:, j] = X_test[c].map(mapping).fillna(unk_idx).to_numpy(dtype=np.int32)
        cards.append(len(cats) + (1 if reserve_unk else 0))
    return tr_int, te_int, cols, cards


class WeightedChowLiuTree:
    """
    Survey-weighted Chow-Liu dependence tree with hierarchical Dirichlet shrinkage
    toward smoothed training marginals:
      p_tilde(x_i) = (N_eff * p_w(x_i) + alpha_0 / k_i) / (N_eff + alpha_0)
      q(x_i | x_pa) = (N_eff * p_w(x_i, x_pa) + alpha * p_tilde(x_i)) / (N_eff * p_w(x_pa) + alpha)
    """

    def __init__(self, alpha: float = 1.0, alpha_0: float = 1.0):
        self.alpha = float(alpha)
        self.alpha_0 = float(alpha_0)

    def fit_structure(self, X_tr: np.ndarray, w_tr_norm: np.ndarray, cols: List[str], cards: List[int]) -> None:
        d = X_tr.shape[1]
        self.cols = cols
        self.cards = cards
        self.mi_mat = np.zeros((d, d), dtype=np.float64)
        for i in range(d):
            for j in range(i + 1, d):
                mi = weighted_mi_bits(X_tr[:, i], X_tr[:, j], w_tr_norm, cards[i], cards[j])
                self.mi_mat[i, j] = mi
                self.mi_mat[j, i] = mi

        mst = minimum_spanning_tree(-self.mi_mat)
        adj: List[List[int]] = [[] for _ in range(d)]
        edges = []
        coo = mst.tocoo()
        for u, v, val in zip(coo.row, coo.col, coo.data):
            adj[u].append(v)
            adj[v].append(u)
            edges.append((int(u), int(v), float(-val)))
        edges.sort(key=lambda e: e[2], reverse=True)
        self.edges = edges

        # Root at highest total tree-MI hub for BFS ordering
        tree_deg_mi = np.zeros(d)
        for u, v, mi in edges:
            tree_deg_mi[u] += mi
            tree_deg_mi[v] += mi
        self.root = int(np.argmax(tree_deg_mi))

        self.parent: Dict[int, Optional[int]] = {self.root: None}
        self.bfs_order: List[int] = []
        q = deque([self.root])
        while q:
            u = q.popleft()
            self.bfs_order.append(u)
            for v in adj[u]:
                if v not in self.parent:
                    self.parent[v] = u
                    q.append(v)

    def fit_parameters(self, X_tr: np.ndarray, w_tr_norm: np.ndarray, neff: float) -> None:
        self.neff = float(neff)
        d = len(self.cols)
        self.marginals: Dict[int, np.ndarray] = {}
        self.cpts: Dict[int, np.ndarray] = {}

        for i in range(d):
            ki = self.cards[i]
            p_emp = np.bincount(X_tr[:, i], weights=w_tr_norm, minlength=ki)
            self.marginals[i] = (neff * p_emp + self.alpha_0 / ki) / (neff + self.alpha_0)

        for i in self.bfs_order:
            pa = self.parent[i]
            if pa is None:
                continue
            ki, kpa = self.cards[i], self.cards[pa]
            joint = np.bincount(
                X_tr[:, pa] * ki + X_tr[:, i], weights=w_tr_norm, minlength=kpa * ki
            ).reshape(kpa, ki)
            pa_marg = joint.sum(axis=1, keepdims=True)
            prior = self.marginals[i][None, :]
            cpt = (neff * joint + self.alpha * prior) / (neff * pa_marg + self.alpha)
            # Ensure exact row normalization
            cpt = cpt / cpt.sum(axis=1, keepdims=True)
            self.cpts[i] = cpt

    def per_sample_neg_log2_prob(self, X_eval: np.ndarray) -> Tuple[np.ndarray, Dict[int, float]]:
        n, d = X_eval.shape
        total_nll = np.zeros(n, dtype=np.float64)
        node_nll: Dict[int, np.ndarray] = {}
        for i in self.bfs_order:
            pa = self.parent[i]
            if pa is None:
                probs = self.marginals[i][X_eval[:, i]]
            else:
                probs = self.cpts[i][X_eval[:, pa], X_eval[:, i]]
            nll_i = -np.log2(np.clip(probs, 1e-15, 1.0))
            node_nll[i] = nll_i
            total_nll += nll_i
        return total_nll, node_nll


def tune_chow_liu_alpha(
    X_tr_df: pd.DataFrame,
    w_tr_raw: np.ndarray,
    fsu_tr: np.ndarray,
    alphas: List[float],
) -> Tuple[float, List[Dict]]:
    """Select Dirichlet shrinkage alpha via 5-fold FSU-grouped cross-validation inside train."""
    unique_fsus = np.unique(fsu_tr)
    rng = np.random.default_rng(SEED)
    perm = unique_fsus.copy()
    rng.shuffle(perm)
    fsu_to_fold = {f: idx % 5 for idx, f in enumerate(perm)}
    fold_ids = pd.Series(fsu_tr).map(fsu_to_fold).to_numpy()

    cv_records = []
    fold_encoded = []
    for f in range(5):
        val_m = fold_ids == f
        fit_m = ~val_m
        assert_no_split_leakage(fsu_tr[fit_m], fsu_tr[val_m], f"ChowLiu_CV_fold_{f}")
        f_int, v_int, cols_f, cards_f = integerize_dataframe(
            X_tr_df.iloc[fit_m], X_tr_df.iloc[val_m], reserve_unk=True
        )
        fold_encoded.append((f, fit_m, val_m, f_int, v_int, cols_f, cards_f))

    for alpha in alphas:
        fold_ces = []
        for f, fit_m, val_m, f_int, v_int, cols_f, cards_f in fold_encoded:
            w_fit = w_tr_raw[fit_m] / w_tr_raw[fit_m].sum()
            w_val = w_tr_raw[val_m] / w_tr_raw[val_m].sum()
            cl = WeightedChowLiuTree(alpha=alpha)
            cl.fit_structure(f_int, w_fit, cols_f, cards_f)
            cl.fit_parameters(f_int, w_fit, kish_neff(w_tr_raw[fit_m]))
            nll, _ = cl.per_sample_neg_log2_prob(v_int)
            fold_ces.append(float(np.sum(w_val * nll)))
        cv_records.append({"alpha": alpha, "cv_mean_ce_bits": float(np.mean(fold_ces))})
    best = min(cv_records, key=lambda r: r["cv_mean_ce_bits"])
    return float(best["alpha"]), cv_records


# ==============================================================================
# 4. GENUINE AUTOREGRESSIVE CONDITIONAL DENSITY ESTIMATORS (AR-Logit & AR-MLP)
# ==============================================================================
def fit_eval_autoregressive_models(
    X_tr_df: pd.DataFrame,
    X_te_df: pd.DataFrame,
    w_tr_norm: np.ndarray,
    w_te_norm: np.ndarray,
    neff_tr: float,
    order_cols: List[str],
    eps_smooth: float = 1e-3,
) -> Dict:
    """
    Fit two genuine factorized autoregressive density estimators along `order_cols`:
      q(x) = q_0(x_{s0}) * prod_{j=1}^{d-1} q_j(x_{sj} | x_{s0..s(j-1)})
    using:
      1. AR-Logit: L2-regularized multinomial LogisticRegression on one-hot prefix
      2. AR-MLP  : 1-hidden-layer Neural MLP (64 ReLU units) on one-hot prefix
    Every conditional distribution is smoothed with eps_smooth * p_marginal_train
    over the full category support to guarantee strict positivity and normalization.
    """
    tr_int, te_int, cols, cards = integerize_dataframe(X_tr_df[order_cols], X_te_df[order_cols])
    n_tr, d = tr_int.shape
    n_te = te_int.shape[0]
    sw_tr = w_tr_norm * n_tr  # mean weight = 1.0

    # Pre-encode all columns into sparse one-hot blocks once, then slice prefixes
    ohe = OneHotEncoder(
        categories=[list(range(k)) for k in cards],
        sparse_output=True,
        dtype=np.float32,
        handle_unknown="ignore",
    )
    X_tr_ohe = ohe.fit_transform(tr_int)
    X_te_ohe = ohe.transform(te_int)
    col_offsets = np.cumsum([0] + cards)

    # Root variable j=0 (smoothed training marginal)
    k0 = cards[0]
    p0_emp = np.bincount(tr_int[:, 0], weights=w_tr_norm, minlength=k0)
    p0 = (neff_tr * p0_emp + 1.0 / k0) / (neff_tr + 1.0)
    nll0 = -np.log2(np.clip(p0[te_int[:, 0]], 1e-15, 1.0))

    results = {
        "AR-Logit": {"total_nll": nll0.copy(), "steps": [{"step": 0, "col": cols[0], "k": k0, "ce_bits": float(np.sum(w_te_norm * nll0))}]},
        "AR-MLP": {"total_nll": nll0.copy(), "steps": [{"step": 0, "col": cols[0], "k": k0, "ce_bits": float(np.sum(w_te_norm * nll0))}]},
    }
    eps_grid = [1e-4, 1e-3, 1e-2]
    eps_totals = {m: {e: nll0.copy() for e in eps_grid} for m in ("AR-Logit", "AR-MLP")}
    mlp_unconv_steps = 0

    for j in range(1, d):
        kj = cards[j]
        p_marg_emp = np.bincount(tr_int[:, j], weights=w_tr_norm, minlength=kj)
        p_marg = (neff_tr * p_marg_emp + 1.0 / kj) / (neff_tr + 1.0)

        end_feat = int(col_offsets[j])
        X_tr_pref = X_tr_ohe[:, :end_feat]
        X_te_pref = X_te_ohe[:, :end_feat]
        y_tr_j = tr_int[:, j]
        y_te_j = te_int[:, j]

        uniq_y = np.unique(y_tr_j)
        if len(uniq_y) < 2:
            # Degenerate constant target in train
            probs_full = np.tile(p_marg, (n_te, 1))
            for m in ("AR-Logit", "AR-MLP"):
                nll_j = -np.log2(np.clip(probs_full[np.arange(n_te), y_te_j], 1e-15, 1.0))
                results[m]["total_nll"] += nll_j
                results[m]["steps"].append({"step": j, "col": cols[j], "k": kj, "ce_bits": float(np.sum(w_te_norm * nll_j))})
                for e in eps_grid:
                    eps_totals[m][e] += nll_j
            continue

        models = {
            "AR-Logit": LogisticRegression(C=1.0, max_iter=250, tol=1e-3, random_state=SEED),
            "AR-MLP": MLPClassifier(
                hidden_layer_sizes=(64,),
                activation="relu",
                batch_size=2048,
                max_iter=200,
                alpha=1e-3,
                early_stopping=True,
                validation_fraction=0.1,
                tol=1e-4,
                n_iter_no_change=10,
                random_state=SEED,
            ),
        }

        for mname, clf in models.items():
            clf.fit(X_tr_pref, y_tr_j, sample_weight=sw_tr)
            if mname == "AR-MLP" and getattr(clf, "n_iter_", 0) >= 200:
                mlp_unconv_steps += 1
            probs_sub = clf.predict_proba(X_te_pref)
            probs_full = np.zeros((n_te, kj), dtype=np.float64)
            probs_full[:, clf.classes_.astype(int)] = probs_sub

            for e in eps_grid:
                sm = (1.0 - e) * probs_full + e * p_marg[None, :]
                nll_e = -np.log2(np.clip(sm[np.arange(n_te), y_te_j], 1e-15, 1.0))
                eps_totals[mname][e] += nll_e
                if e == eps_smooth:
                    results[mname]["total_nll"] += nll_e
                    results[mname]["steps"].append({
                        "step": j,
                        "col": cols[j],
                        "k": kj,
                        "ce_bits": float(np.sum(w_te_norm * nll_e)),
                    })
        print(f"  [AR] {j:2d}/{d-1} {cols[j]:26s} | AR-Logit={results['AR-Logit']['steps'][-1]['ce_bits']:.4f} | AR-MLP={results['AR-MLP']['steps'][-1]['ce_bits']:.4f}")

    return {
        "results": results,
        "ar_mlp_unconverged_steps": int(mlp_unconv_steps),
        "ar_mlp_total_steps": int(max(0, d - 1)),
        "eps_sensitivity": {
            m: {str(e): float(np.sum(w_te_norm * arr)) for e, arr in d_e.items()}
            for m, d_e in eps_totals.items()
        },
    }


# ==============================================================================
# 5. DISCRETE Y TARGETS & GENERALIZABLE DETERMINISTIC INFORMATION BOTTLENECK
# ==============================================================================
def build_y_targets(
    Y_tr: np.ndarray,
    Y_te: np.ndarray,
    w_tr_norm: np.ndarray,
    w_te_norm: np.ndarray,
    k_arch: int = 10,
) -> Dict:
    """
    Construct two discrete daily-outcome targets strictly from train:
      1. Y_arch (K=10): Survey-weighted K-means in Hellinger space sqrt(Y_alloc / 1440)
      2. Y_dom  (K<=9): Deterministic dominant waking division (argmax over divisions 1..8,
         or class 8 = Self-care-only if waking total < 60 min).
    """
    # 1. Y_arch (K=10)
    H_tr = np.sqrt(np.clip(Y_tr, 0.0, 1440.0) / 1440.0)
    H_te = np.sqrt(np.clip(Y_te, 0.0, 1440.0) / 1440.0)
    km = KMeans(n_clusters=k_arch, n_init=20, random_state=SEED)
    km.fit(H_tr, sample_weight=w_tr_norm * len(Y_tr))
    y_arch_tr = km.predict(H_tr)
    y_arch_te = km.predict(H_te)

    # Order archetypes cleanly by weighted prevalence descending
    prev = np.bincount(y_arch_tr, weights=w_tr_norm, minlength=k_arch)
    order = np.argsort(-prev)
    remap = np.empty(k_arch, dtype=int)
    remap[order] = np.arange(k_arch)
    y_arch_tr = remap[y_arch_tr]
    y_arch_te = remap[y_arch_te]

    # Compute continuous Y_alloc R^2 explained by K=10 discrete archetypes on holdout
    centroids_tr = np.zeros((k_arch, 9), dtype=np.float64)
    for c in range(k_arch):
        m = y_arch_tr == c
        if np.any(m):
            centroids_tr[c] = np.average(Y_tr[m], axis=0, weights=w_tr_norm[m])

    y_mean_te = np.average(Y_te, axis=0, weights=w_te_norm)
    sst_te = np.sum(w_te_norm[:, None] * (Y_te - y_mean_te[None, :]) ** 2)
    sse_arch_te = np.sum(w_te_norm[:, None] * (Y_te - centroids_tr[y_arch_te]) ** 2)
    r2_arch_te = float(1.0 - sse_arch_te / sst_te)

    arch_rows = []
    for c in range(k_arch):
        m_tr = y_arch_tr == c
        share = float(np.sum(w_tr_norm[m_tr]))
        row = {"archetype": c, "weighted_share": share}
        for k_idx, ycol in enumerate(Y_COLS):
            row[ycol] = float(centroids_tr[c, k_idx])
        arch_rows.append(row)

    # 2. Y_dom (rule-based dominant waking division 0..8 -> 9 classes)
    def _dom_waking(Y_mat: np.ndarray) -> np.ndarray:
        waking = Y_mat[:, :8]
        waking_tot = waking.sum(axis=1)
        dom = np.argmax(waking, axis=1)
        return np.where(waking_tot < 60.0, 8, dom)

    y_dom_tr = _dom_waking(Y_tr)
    y_dom_te = _dom_waking(Y_te)

    return {
        "y_arch_tr": y_arch_tr,
        "y_arch_te": y_arch_te,
        "arch_centroids_tr": centroids_tr,
        "arch_r2_te": r2_arch_te,
        "arch_summary": arch_rows,
        "y_dom_tr": y_dom_tr,
        "y_dom_te": y_dom_te,
    }


def compute_jsd_bits(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Row-wise Jensen-Shannon divergence (base 2, bounded in [0, 1] bit) between distributions."""
    P_s = np.clip(P, 1e-12, 1.0)
    P_s = P_s / P_s.sum(axis=1, keepdims=True)
    Q_s = np.clip(Q, 1e-12, 1.0)
    Q_s = Q_s / Q_s.sum(axis=1, keepdims=True)
    M = 0.5 * (P_s + Q_s)
    kl_pm = np.sum(P_s * np.log2(P_s / M), axis=1)
    kl_qm = np.sum(Q_s * np.log2(Q_s / M), axis=1)
    return 0.5 * (kl_pm + kl_qm)


def evaluate_discrete_prediction(
    t_tr: np.ndarray,
    t_te: np.ndarray,
    y_tr: np.ndarray,
    y_te: np.ndarray,
    Y_alloc_tr: np.ndarray,
    Y_alloc_te: np.ndarray,
    w_tr_norm: np.ndarray,
    w_te_norm: np.ndarray,
    n_t: int,
    n_y: int,
) -> Dict[str, float]:
    """Evaluate a discrete persona code T on held-out Y and continuous Y_alloc."""
    # Mutual information I_test(T; Y) and H_test(T)
    joint_te = np.bincount(t_te * n_y + y_te, weights=w_te_norm, minlength=n_t * n_y).reshape(n_t, n_y)
    pt_te = joint_te.sum(axis=1, keepdims=True)
    py_te = joint_te.sum(axis=0, keepdims=True)
    nz = joint_te > 0
    denom = pt_te @ py_te
    mi_ty_te = float(np.sum(joint_te[nz] * np.log2(joint_te[nz] / denom[nz])))

    pt_nz = pt_te.ravel()
    pt_nz = pt_nz[pt_nz > 0]
    h_t_te = float(-np.sum(pt_nz * np.log2(pt_nz)))

    py_nz = py_te.ravel()
    py_nz = py_nz[py_nz > 0]
    h_y_te = float(-np.sum(py_nz * np.log2(py_nz)))

    # Train-fitted decoder for discrete accuracy & continuous Y_alloc prediction
    joint_tr = np.bincount(t_tr * n_y + y_tr, weights=w_tr_norm, minlength=n_t * n_y).reshape(n_t, n_y)
    py_global_tr = np.bincount(y_tr, weights=w_tr_norm, minlength=n_y)
    pt_tr = joint_tr.sum(axis=1, keepdims=True)
    y_map = np.where(pt_tr.ravel() > 0, np.argmax(joint_tr, axis=1), int(np.argmax(py_global_tr)))
    acc_te = float(np.sum(w_te_norm[y_map[t_te] == y_te]))

    # Continuous Y_alloc centroid per code T from train
    y_mean_tr = np.average(Y_alloc_tr, axis=0, weights=w_tr_norm)
    cent_y = np.tile(y_mean_tr, (n_t, 1))
    for t in range(n_t):
        m = t_tr == t
        if np.any(m):
            cent_y[t] = np.average(Y_alloc_tr[m], axis=0, weights=w_tr_norm[m])

    pred_alloc_te = cent_y[t_te]
    y_mean_te = np.average(Y_alloc_te, axis=0, weights=w_te_norm)
    sst = np.sum(w_te_norm[:, None] * (Y_alloc_te - y_mean_te[None, :]) ** 2)
    sse = np.sum(w_te_norm[:, None] * (Y_alloc_te - pred_alloc_te) ** 2)
    r2_alloc = float(1.0 - sse / sst)

    jsd = float(np.sum(w_te_norm * compute_jsd_bits(Y_alloc_te / 1440.0, pred_alloc_te / 1440.0)))

    return {
        "active_codes_te": int((pt_te.ravel() > 0).sum()),
        "H_T_bits": h_t_te,
        "I_TY_bits": mi_ty_te,
        "NMI": mi_ty_te / h_y_te if h_y_te > 0 else 0.0,
        "H_Y_bits": h_y_te,
        "acc": acc_te,
        "alloc_R2": r2_alloc,
        "alloc_JSD_bits": jsd,
    }


def _prepare_hgb_categorical_matrix(
    X_tr_df: pd.DataFrame,
    X_te_df: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """
    Encode categorical columns for HistGradientBoostingClassifier (which enforces
    cardinality <= 255 per categorical feature). Columns with <= 254 training
    categories are encoded directly (with 254 reserved for unseen test categories);
    columns with > 254 categories are losslessly decomposed into two base-250
    categorical digits (code // 250, code % 250) so all categories stay exact.
    """
    tr_cols: List[np.ndarray] = []
    te_cols: List[np.ndarray] = []
    for c in X_tr_df.columns:
        cats = pd.Index(sorted(X_tr_df[c].unique()))
        k = len(cats)
        mapping = {v: idx for idx, v in enumerate(cats)}
        tr_code = X_tr_df[c].map(mapping).to_numpy(dtype=np.int32)
        te_mapped = X_te_df[c].map(mapping).to_numpy(dtype=np.float32)
        if k <= 254:
            tr_cols.append(tr_code.astype(np.float32))
            te_cols.append(te_mapped)
        else:
            tr_cols.append((tr_code // 250).astype(np.float32))
            tr_cols.append((tr_code % 250).astype(np.float32))
            te_hi = np.where(np.isnan(te_mapped), np.nan, np.floor(te_mapped / 250.0)).astype(np.float32)
            te_lo = np.where(np.isnan(te_mapped), np.nan, np.mod(te_mapped, 250.0)).astype(np.float32)
            te_cols.append(te_hi)
            te_cols.append(te_lo)
    X_tr_mat = np.column_stack(tr_cols)
    X_te_mat = np.column_stack(te_cols)
    cat_idx = list(range(X_tr_mat.shape[1]))
    return X_tr_mat, X_te_mat, cat_idx


def fit_calibrated_predictor_oof(
    X_tr_df: pd.DataFrame,
    X_te_df: pd.DataFrame,
    y_tr: np.ndarray,
    w_tr_raw: np.ndarray,
    fsu_tr: np.ndarray,
    n_classes: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fit HistGradientBoostingClassifier with native categorical features + sample_weight:
      - 5-fold FSU-grouped out-of-fold P_hat(Y | X) on train (unbiased input to DIB)
      - Full-train fit P_hat(Y | X) scored on unseen holdout.
    """
    X_tr_ord, X_te_ord, cat_idx = _prepare_hgb_categorical_matrix(X_tr_df, X_te_df)

    unique_fsus = np.unique(fsu_tr)
    rng = np.random.default_rng(SEED)
    perm = unique_fsus.copy()
    rng.shuffle(perm)
    fsu_to_fold = {f: idx % 5 for idx, f in enumerate(perm)}
    fold_ids = pd.Series(fsu_tr).map(fsu_to_fold).to_numpy()

    oof_probs = np.zeros((len(X_tr_df), n_classes), dtype=np.float64)
    for f in range(5):
        val_m = fold_ids == f
        fit_m = ~val_m
        assert_no_split_leakage(fsu_tr[fit_m], fsu_tr[val_m], f"HGB_OOF_fold_{f}")
        sw = w_tr_raw[fit_m] / np.mean(w_tr_raw[fit_m])
        clf = HistGradientBoostingClassifier(
            max_iter=120,
            learning_rate=0.08,
            max_leaf_nodes=31,
            categorical_features=cat_idx,
            early_stopping=True,
            n_iter_no_change=10,
            random_state=SEED + f,
        )
        clf.fit(X_tr_ord[fit_m], y_tr[fit_m], sample_weight=sw)
        p = clf.predict_proba(X_tr_ord[val_m])
        tmp = np.zeros((int(val_m.sum()), n_classes), dtype=np.float64)
        tmp[:, clf.classes_.astype(int)] = p
        oof_probs[val_m] = tmp

    sw_full = w_tr_raw / np.mean(w_tr_raw)
    clf_full = HistGradientBoostingClassifier(
        max_iter=120,
        learning_rate=0.08,
        max_leaf_nodes=31,
        categorical_features=cat_idx,
        early_stopping=True,
        n_iter_no_change=10,
        random_state=SEED,
    )
    clf_full.fit(X_tr_ord, y_tr, sample_weight=sw_full)
    te_probs = np.zeros((len(X_te_df), n_classes), dtype=np.float64)
    te_probs[:, clf_full.classes_.astype(int)] = clf_full.predict_proba(X_te_ord)

    oof_probs = np.clip(oof_probs, 1e-6, 1.0)
    oof_probs /= oof_probs.sum(axis=1, keepdims=True)
    te_probs = np.clip(te_probs, 1e-6, 1.0)
    te_probs /= te_probs.sum(axis=1, keepdims=True)
    return oof_probs, te_probs


def fit_eval_direct_hgbr_oof(
    X_tr_df: pd.DataFrame,
    X_te_df: pd.DataFrame,
    Y_alloc_tr: np.ndarray,
    w_tr_raw: np.ndarray,
    fsu_tr: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Direct multi-output continuous regression baseline predicting all 9 ICATUS divisions
    without passing through discrete archetypes:
      - 5-fold cluster-grouped OOF Y_hat_direct(x) on train
      - Full-train fit Y_hat_direct(x) on holdout
    Predictions are clipped >= 0 and renormalized to sum to 1440.0 min/day.
    """
    X_tr_ord, X_te_ord, cat_idx = _prepare_hgb_categorical_matrix(X_tr_df, X_te_df)
    n_dims = Y_alloc_tr.shape[1]

    unique_fsus = np.unique(fsu_tr)
    rng = np.random.default_rng(SEED)
    perm = unique_fsus.copy()
    rng.shuffle(perm)
    fsu_to_fold = {f: idx % 5 for idx, f in enumerate(perm)}
    fold_ids = pd.Series(fsu_tr).map(fsu_to_fold).to_numpy()

    oof_pred = np.zeros((len(X_tr_df), n_dims), dtype=np.float64)
    te_pred = np.zeros((len(X_te_df), n_dims), dtype=np.float64)
    sw_full = w_tr_raw / np.mean(w_tr_raw)
    w_tr_n = w_tr_raw / np.sum(w_tr_raw)
    fallback = np.average(Y_alloc_tr, axis=0, weights=w_tr_n)

    for d in range(n_dims):
        y_col_tr = Y_alloc_tr[:, d]
        if float(np.std(y_col_tr)) < 1e-12:
            oof_pred[:, d] = float(fallback[d])
            te_pred[:, d] = float(fallback[d])
            continue
        for f in range(5):
            val_m = fold_ids == f
            fit_m = ~val_m
            assert_no_split_leakage(fsu_tr[fit_m], fsu_tr[val_m], f"HGBR_OOF_d{d}_f{f}")
            sw = w_tr_raw[fit_m] / np.mean(w_tr_raw[fit_m])
            reg = HistGradientBoostingRegressor(
                max_iter=120,
                learning_rate=0.08,
                max_leaf_nodes=31,
                categorical_features=cat_idx,
                early_stopping=True,
                n_iter_no_change=10,
                random_state=SEED + 100 * d + f,
            )
            reg.fit(X_tr_ord[fit_m], y_col_tr[fit_m], sample_weight=sw)
            oof_pred[val_m, d] = reg.predict(X_tr_ord[val_m])

        reg_full = HistGradientBoostingRegressor(
            max_iter=120,
            learning_rate=0.08,
            max_leaf_nodes=31,
            categorical_features=cat_idx,
            early_stopping=True,
            n_iter_no_change=10,
            random_state=SEED + 100 * d,
        )
        reg_full.fit(X_tr_ord, y_col_tr, sample_weight=sw_full)
        te_pred[:, d] = reg_full.predict(X_te_ord)

    def _renorm(P: np.ndarray) -> np.ndarray:
        P_clip = np.clip(P, 0.0, None)
        s = P_clip.sum(axis=1, keepdims=True)
        out = np.where(s > 1e-12, (P_clip / np.where(s > 1e-12, s, 1.0)) * 1440.0, 0.0)
        z = s.ravel() <= 1e-12
        if np.any(z):
            out[z] = fallback
        return out

    return _renorm(oof_pred), _renorm(te_pred)


def run_dib_sweep(
    p_y_given_x_tr: np.ndarray,
    p_y_given_x_te: np.ndarray,
    y_tr: np.ndarray,
    y_te: np.ndarray,
    Y_alloc_tr: np.ndarray,
    Y_alloc_te: np.ndarray,
    w_tr_norm: np.ndarray,
    w_te_norm: np.ndarray,
    fsu_te: np.ndarray,
    betas: List[float],
    m_max: int = 64,
    compute_ci: bool = True,
    fsu_tr: Optional[np.ndarray] = None,
) -> List[Dict]:
    """
    Strouse & Schwab (2017) Deterministic Information Bottleneck (DIB) annealed sweep:
      t*(x) = argmin_t [ -log2 q(t) + beta * D_KL(p(Y|x) || q(Y|t)) ]
    Annealed from large beta down to small beta starting from M_max K-means clusters
    on p(Y|x) in train, then applied out-of-sample to held-out p(Y|x).
    When fsu_tr is provided, an internal cluster-grouped 80/20 split inside train
    scores each beta on inner validation so operating points can be selected without
    peeking at the held-out test set.
    """
    n_y = p_y_given_x_tr.shape[1]

    # Inner validation split strictly inside train (if requested)
    val_metrics_by_beta: Dict[float, Dict[str, float]] = {}
    if fsu_tr is not None:
        uniq_f = np.unique(fsu_tr)
        rng_v = np.random.default_rng(SEED + 101)
        perm_f = uniq_f.copy()
        rng_v.shuffle(perm_f)
        if len(perm_f) >= 5:
            n_val_f = max(1, int(round(0.20 * len(perm_f))))
            val_f_set = set(perm_f[:n_val_f].tolist())
            in_val_m = pd.Series(fsu_tr).isin(val_f_set).to_numpy()
            in_tr_m = ~in_val_m
            assert_no_split_leakage(fsu_tr[in_tr_m], fsu_tr[in_val_m], "DIB_inner_val")
            p_itr, p_ival = p_y_given_x_tr[in_tr_m], p_y_given_x_tr[in_val_m]
            w_itr = w_tr_norm[in_tr_m] / w_tr_norm[in_tr_m].sum()
            w_ival = w_tr_norm[in_val_m] / w_tr_norm[in_val_m].sum()
            km_v = KMeans(n_clusters=min(m_max, len(p_itr)), n_init=10, random_state=SEED)
            km_v.fit(p_itr, sample_weight=w_itr * len(p_itr))
            tv_cur = km_v.labels_.copy()
            for beta_v in sorted(betas, reverse=True):
                for _it in range(25):
                    qt_v = np.bincount(tv_cur, weights=w_itr, minlength=m_max)
                    act_v = np.where(qt_v > 0)[0]
                    qyt_v = np.zeros((m_max, n_y), dtype=np.float64)
                    for tv in act_v:
                        mv = tv_cur == tv
                        qyt_v[tv] = (w_itr[mv, None] * p_itr[mv]).sum(axis=0) / qt_v[tv]
                    lqt = np.log2(qt_v[act_v])[None, :]
                    lqyt = np.log2(np.clip(qyt_v[act_v], 1e-12, 1.0))
                    tv_new = act_v[np.argmin(-lqt - beta_v * (p_itr @ lqyt.T), axis=1)]
                    if np.array_equal(tv_new, tv_cur):
                        break
                    tv_cur = tv_new
                qt_v = np.bincount(tv_cur, weights=w_itr, minlength=m_max)
                act_v = np.where(qt_v > 0)[0]
                qyt_v = np.zeros((m_max, n_y), dtype=np.float64)
                for tv in act_v:
                    mv = tv_cur == tv
                    qyt_v[tv] = (w_itr[mv, None] * p_itr[mv]).sum(axis=0) / qt_v[tv]
                lqt = np.log2(qt_v[act_v])[None, :]
                lqyt = np.log2(np.clip(qyt_v[act_v], 1e-12, 1.0))
                tv_val = act_v[np.argmin(-lqt - beta_v * (p_ival @ lqyt.T), axis=1)]
                amap_v = {old: new for new, old in enumerate(act_v)}
                tv_tr_c = pd.Series(tv_cur).map(amap_v).to_numpy(dtype=int)
                tv_val_c = pd.Series(tv_val).map(amap_v).to_numpy(dtype=int)
                ev_v = evaluate_discrete_prediction(
                    tv_tr_c, tv_val_c, y_tr[in_tr_m], y_tr[in_val_m],
                    Y_alloc_tr[in_tr_m], Y_alloc_tr[in_val_m], w_itr, w_ival, len(act_v), n_y
                )
                val_metrics_by_beta[float(beta_v)] = {
                    "val_H_T_bits": ev_v["H_T_bits"],
                    "val_I_TY_bits": ev_v["I_TY_bits"],
                    "val_alloc_R2": ev_v["alloc_R2"],
                }

    km = KMeans(n_clusters=m_max, n_init=10, random_state=SEED)
    km.fit(p_y_given_x_tr, sample_weight=w_tr_norm * len(p_y_given_x_tr))
    t_cur = km.labels_.copy()

    log_p_tr = np.log2(p_y_given_x_tr)
    neg_h_p_tr = np.sum(p_y_given_x_tr * log_p_tr, axis=1, keepdims=True)  # -H(Y|x)
    log_p_te = np.log2(p_y_given_x_te)

    def _assign(log_p_x: np.ndarray, p_x: np.ndarray, q_t: np.ndarray, q_y_t: np.ndarray, beta: float) -> np.ndarray:
        active = np.where(q_t > 0)[0]
        # -log2 q(t) + beta * (sum_y p(y|x) log2(p(y|x)/q(y|t)))
        # Notice sum_y p(y|x) log2 p(y|x) is constant wrt t, so minimize:
        #   -log2 q(t) - beta * (p(Y|x) @ log2 q(Y|t).T)
        log_qt = np.log2(q_t[active])[None, :]
        log_qyt = np.log2(np.clip(q_y_t[active], 1e-12, 1.0))  # (n_act, n_y)
        cross = p_x @ log_qyt.T  # (n, n_act)
        cost = -log_qt - beta * cross
        best_local = np.argmin(cost, axis=1)
        return active[best_local]

    rows = []
    # Sweep descending beta (annealing from high resolution to low rate)
    for beta in sorted(betas, reverse=True):
        for _it in range(25):
            q_t = np.bincount(t_cur, weights=w_tr_norm, minlength=m_max)
            active = np.where(q_t > 0)[0]
            q_y_t = np.zeros((m_max, n_y), dtype=np.float64)
            for t in active:
                m = t_cur == t
                q_y_t[t] = (w_tr_norm[m, None] * p_y_given_x_tr[m]).sum(axis=0) / q_t[t]
            t_new = _assign(log_p_tr, p_y_given_x_tr, q_t, q_y_t, beta)
            if np.array_equal(t_new, t_cur):
                break
            t_cur = t_new

        # Finalize cluster parameters from converged assignment on train
        q_t = np.bincount(t_cur, weights=w_tr_norm, minlength=m_max)
        active = np.where(q_t > 0)[0]
        q_y_t = np.zeros((m_max, n_y), dtype=np.float64)
        for t in active:
            m = t_cur == t
            q_y_t[t] = (w_tr_norm[m, None] * p_y_given_x_tr[m]).sum(axis=0) / q_t[t]

        t_te = _assign(log_p_te, p_y_given_x_te, q_t, q_y_t, beta)
        # Re-index active clusters contiguously 0..n_act-1
        act_map = {old: new for new, old in enumerate(active)}
        t_tr_c = pd.Series(t_cur).map(act_map).to_numpy(dtype=int)
        t_te_c = pd.Series(t_te).map(act_map).to_numpy(dtype=int)

        metrics = evaluate_discrete_prediction(
            t_tr_c, t_te_c, y_tr, y_te, Y_alloc_tr, Y_alloc_te, w_tr_norm, w_te_norm, len(active), n_y
        )
        metrics["beta"] = float(beta)
        if float(beta) in val_metrics_by_beta:
            metrics.update(val_metrics_by_beta[float(beta)])

        if compute_ci:
            # Fast 200-replicate FSU-cluster bootstrap using FSU-level sufficient statistics
            _, fsu_idx = np.unique(fsu_te, return_inverse=True)
            n_fsu = int(fsu_idx.max()) + 1
            n_t = len(active)
            # Joint counts per FSU: shape (n_fsu, n_t, n_y)
            fsu_ty = np.zeros((n_fsu, n_t * n_y), dtype=np.float64)
            ty_flat = t_te_c * n_y + y_te
            for g in range(n_fsu):
                gm = fsu_idx == g
                fsu_ty[g] = np.bincount(ty_flat[gm], weights=w_te_norm[gm], minlength=n_t * n_y)
            fsu_ty = fsu_ty.reshape(n_fsu, n_t, n_y)

            # Continuous Y_alloc centroid per code T from train
            y_mean_tr_c = np.average(Y_alloc_tr, axis=0, weights=w_tr_norm)
            cent_y_c = np.tile(y_mean_tr_c, (n_t, 1))
            for t_i in range(n_t):
                m_i = t_tr_c == t_i
                if np.any(m_i):
                    cent_y_c[t_i] = np.average(Y_alloc_tr[m_i], axis=0, weights=w_tr_norm[m_i])
            err_sq = np.sum((Y_alloc_te - cent_y_c[t_te_c]) ** 2, axis=1)
            fsu_w = np.bincount(fsu_idx, weights=w_te_norm, minlength=n_fsu)
            fsu_sse = np.bincount(fsu_idx, weights=w_te_norm * err_sq, minlength=n_fsu)
            fsu_sy = np.zeros((n_fsu, 9), dtype=np.float64)
            fsu_sy2 = np.bincount(fsu_idx, weights=w_te_norm * np.sum(Y_alloc_te ** 2, axis=1), minlength=n_fsu)
            for col_k in range(9):
                fsu_sy[:, col_k] = np.bincount(fsu_idx, weights=w_te_norm * Y_alloc_te[:, col_k], minlength=n_fsu)

            rng_b = np.random.default_rng(SEED)
            ht_b = np.empty(N_BOOT, dtype=np.float64)
            ity_b = np.empty(N_BOOT, dtype=np.float64)
            r2_b = np.empty(N_BOOT, dtype=np.float64)
            for b in range(N_BOOT):
                picked = rng_b.integers(0, n_fsu, size=n_fsu)
                w_tot_b = fsu_w[picked].sum()
                joint_b = fsu_ty[picked].sum(axis=0) / w_tot_b
                pt_b = joint_b.sum(axis=1, keepdims=True)
                py_b = joint_b.sum(axis=0, keepdims=True)
                nz_b = joint_b > 0
                ity_b[b] = np.sum(joint_b[nz_b] * np.log2(joint_b[nz_b] / (pt_b @ py_b)[nz_b]))
                pt_nz = pt_b.ravel()[pt_b.ravel() > 0]
                ht_b[b] = -np.sum(pt_nz * np.log2(pt_nz))
                mean_y_b = fsu_sy[picked].sum(axis=0) / w_tot_b
                sst_b = fsu_sy2[picked].sum() / w_tot_b - np.sum(mean_y_b ** 2)
                sse_b = fsu_sse[picked].sum() / w_tot_b
                r2_b[b] = 1.0 - sse_b / sst_b

            metrics["H_T_ci_low"], metrics["H_T_ci_high"] = map(float, np.percentile(ht_b, [2.5, 97.5]))
            metrics["I_TY_ci_low"], metrics["I_TY_ci_high"] = map(float, np.percentile(ity_b, [2.5, 97.5]))
            metrics["alloc_R2_ci_low"], metrics["alloc_R2_ci_high"] = map(float, np.percentile(r2_b, [2.5, 97.5]))

        rows.append(metrics)

    rows.sort(key=lambda r: r["H_T_bits"])
    return rows


def run_greedy_feature_selection(
    X_tr_df: pd.DataFrame,
    X_te_df: pd.DataFrame,
    y_tr: np.ndarray,
    y_te: np.ndarray,
    Y_alloc_tr: np.ndarray,
    Y_alloc_te: np.ndarray,
    w_tr_norm: np.ndarray,
    w_te_norm: np.ndarray,
    max_steps: int = 10,
) -> List[Dict]:
    """
    Greedy forward attribute selection maximizing train-smoothed mutual information
    with Y_arch, evaluated out-of-sample on holdout at each step k=1..max_steps.
    """
    tr_int, te_int, cols, cards = integerize_dataframe(X_tr_df, X_te_df)
    n_y = int(max(y_tr.max(), y_te.max())) + 1
    selected: List[int] = []
    remaining = list(range(len(cols)))
    cur_tr_code = np.zeros(len(X_tr_df), dtype=np.int64)
    cur_te_code = np.zeros(len(X_te_df), dtype=np.int64)
    rows = []

    for step in range(1, max_steps + 1):
        best_j = -1
        best_mi = -1.0
        for j in remaining:
            cand_tr = cur_tr_code * cards[j] + tr_int[:, j]
            _, inv = np.unique(cand_tr, return_inverse=True)
            k_cand = int(inv.max()) + 1
            # Penalize tiny cells with Laplace-1 shrinkage on train joint for greedy score
            joint = np.bincount(inv * n_y + y_tr, weights=w_tr_norm, minlength=k_cand * n_y).reshape(k_cand, n_y)
            pt = joint.sum(axis=1, keepdims=True)
            py = joint.sum(axis=0, keepdims=True)
            nz = joint > 0
            mi = float(np.sum(joint[nz] * np.log2(joint[nz] / (pt @ py)[nz])))
            # Adjusted BIC-like penalty to avoid picking high-cardinality ID columns prematurely
            penalized = mi - 0.5 * (k_cand * (n_y - 1)) * math.log2(len(X_tr_df)) / len(X_tr_df)
            if penalized > best_mi:
                best_mi = penalized
                best_j = j

        selected.append(best_j)
        remaining.remove(best_j)
        cur_tr_code = cur_tr_code * cards[best_j] + tr_int[:, best_j]
        cur_te_code = cur_te_code * cards[best_j] + te_int[:, best_j]

        # Re-map joint train+test tuple codes contiguously for out-of-sample evaluation
        all_codes = np.concatenate([cur_tr_code, cur_te_code])
        _, all_inv = np.unique(all_codes, return_inverse=True)
        t_tr_c = all_inv[:len(cur_tr_code)]
        t_te_c = all_inv[len(cur_tr_code):]
        n_t = int(all_inv.max()) + 1

        ev = evaluate_discrete_prediction(
            t_tr_c, t_te_c, y_tr, y_te, Y_alloc_tr, Y_alloc_te, w_tr_norm, w_te_norm, n_t, n_y
        )
        ev["step"] = step
        ev["added_col"] = cols[best_j]
        ev["subset_cols"] = [cols[s] for s in selected]
        rows.append(ev)
        print(f"  [Greedy] step={step:2d} +{cols[best_j]:24s} | H_T={ev['H_T_bits']:6.2f}b | I(T;Y)={ev['I_TY_bits']:.3f}b | R2={ev['alloc_R2']:.3f}")

    return rows


# ==============================================================================
# 6. MAIN STAGE 2 EXECUTION
# ==============================================================================
def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[1/6] Loading harmonized India TUS 2024 dataset...")
    df = pd.read_csv(DATA_PATH, dtype=str, low_memory=False)
    with open(META_PATH) as f:
        stage1_meta = json.load(f)

    x_cols = stage1_meta["x_columns"]
    assert len(x_cols) == 26, f"Expected 26 X columns, got {len(x_cols)}"
    X_base = df[x_cols].fillna("__NA__").copy()
    w_raw = df["w_raw"].astype(float).to_numpy()
    Y_alloc = df[Y_COLS].astype(float).to_numpy()
    fsu_codes = df["person_id"].str.split("_", n=1, expand=True)[0].to_numpy()
    hh_codes = df["person_id"].str.rsplit("_", n=1, expand=True)[0].to_numpy()

    is_tr, is_te = make_fsu_stratified_split(X_base, fsu_codes, test_frac=0.20, seed=SEED)
    assert_no_split_leakage(fsu_codes[is_tr], fsu_codes[is_te], "India_TUS_FSU")
    assert_no_split_leakage(hh_codes[is_tr], hh_codes[is_te], "India_TUS_HH")
    assert_no_split_leakage(df["person_id"].to_numpy()[is_tr], df["person_id"].to_numpy()[is_te], "India_TUS_Person")
    w_tr_raw, w_te_raw = w_raw[is_tr], w_raw[is_te]
    w_tr_norm = w_tr_raw / np.sum(w_tr_raw)
    w_te_norm = w_te_raw / np.sum(w_te_raw)
    w_full_norm = w_raw / np.sum(w_raw)
    neff_full, neff_tr, neff_te = kish_neff(w_raw), kish_neff(w_tr_raw), kish_neff(w_te_raw)

    print(f"  Full n={len(df):,} (FSUs={len(np.unique(fsu_codes)):,}, HHs={len(np.unique(hh_codes)):,}, Kish N_eff={neff_full:,.1f})")
    print(f"  Train n={is_tr.sum():,} (FSUs={len(np.unique(fsu_codes[is_tr])):,}, N_eff={neff_tr:,.1f}) | Test n={is_te.sum():,} (FSUs={len(np.unique(fsu_codes[is_te])):,}, N_eff={neff_te:,.1f})")

    # --- 2. Survey-weighted marginal & joint descriptives ---
    print("[2/6] Computing survey-weighted marginal & joint descriptives...")
    marg_rows = []
    for c in x_cols:
        vals = X_base[c].to_numpy()
        k = int(X_base[c].nunique())
        h_max_i = math.log2(k) if k > 1 else 0.0
        h_full = weighted_entropy_bits(vals, w_full_norm)
        h_tr = weighted_entropy_bits(vals[is_tr], w_tr_norm)
        h_te = weighted_entropy_bits(vals[is_te], w_te_norm)
        marg_rows.append({
            "attribute": c,
            "cardinality": k,
            "H_max_bits": h_max_i,
            "H_w_full_bits": h_full,
            "H_w_train_bits": h_tr,
            "H_w_test_bits": h_te,
            "efficiency": h_full / h_max_i if h_max_i > 0 else 0.0,
        })
    marg_df = pd.DataFrame(marg_rows).sort_values("H_w_full_bits", ascending=False)
    marg_df.to_csv(OUT_DIR / "marginal_descriptives.csv", index=False)

    # Empirical sample joint profile counts (explicitly noted as sample-level, not population)
    full_tuples = pd.Series(list(zip(*(X_base[c].to_numpy() for c in x_cols))))
    tr_tuples = full_tuples.iloc[is_tr]
    te_tuples = full_tuples.iloc[is_te]
    tr_set = set(tr_tuples)
    te_overlap_rate = float(np.sum(w_te_norm[te_tuples.isin(tr_set).to_numpy()]))
    h_emp_full = weighted_entropy_bits(full_tuples.to_numpy(), w_full_norm)

    # --- 3. Weighted Chow-Liu Dependence Tree ---
    print("[3/6] Tuning & fitting survey-weighted Chow-Liu dependence tree...")
    X_tr_base = X_base.iloc[is_tr].reset_index(drop=True)
    X_te_base = X_base.iloc[is_te].reset_index(drop=True)
    best_alpha, alpha_cv = tune_chow_liu_alpha(X_tr_base, w_tr_raw, fsu_codes[is_tr], [0.05, 0.25, 1.0, 5.0, 25.0])
    print(f"  Selected Chow-Liu Dirichlet shrinkage alpha={best_alpha} (CV={alpha_cv})")

    tr_int, te_int, base_cols, base_cards = integerize_dataframe(X_tr_base, X_te_base)
    cl_tree = WeightedChowLiuTree(alpha=best_alpha)
    cl_tree.fit_structure(tr_int, w_tr_norm, base_cols, base_cards)
    cl_tree.fit_parameters(tr_int, w_tr_norm, neff_tr)
    cl_nll_te, cl_node_nll_te = cl_tree.per_sample_neg_log2_prob(te_int)
    cl_ci = fsu_cluster_bootstrap_ci(cl_nll_te, w_te_raw, fsu_codes[is_te])

    alpha_sens = {}
    for a in [0.05, 0.25, 1.0, 5.0, 25.0]:
        cl_a = WeightedChowLiuTree(alpha=a)
        cl_a.fit_structure(tr_int, w_tr_norm, base_cols, base_cards)
        cl_a.fit_parameters(tr_int, w_tr_norm, neff_tr)
        nll_a, _ = cl_a.per_sample_neg_log2_prob(te_int)
        alpha_sens[str(a)] = float(np.sum(w_te_norm * nll_a))

    cl_edges_df = pd.DataFrame([
        {"u": base_cols[u], "v": base_cols[v], "MI_bits": mi}
        for u, v, mi in cl_tree.edges
    ])
    cl_edges_df.to_csv(OUT_DIR / "chow_liu_edges.csv", index=False)
    print(f"  Held-out Chow-Liu CE: {cl_ci['estimate']:.4f} bits (95% CI [{cl_ci['ci_low']:.4f}, {cl_ci['ci_high']:.4f}])")

    # --- 4. Genuine Autoregressive Conditional Density Estimators ---
    print("[4/6] Fitting genuine autoregressive conditional density estimators (AR-Logit & AR-MLP)...")
    bfs_cols = [base_cols[i] for i in cl_tree.bfs_order]
    ar_out = fit_eval_autoregressive_models(
        X_tr_base, X_te_base, w_tr_norm, w_te_norm, neff_tr, bfs_cols, eps_smooth=1e-3
    )
    ar_logit_ci = fsu_cluster_bootstrap_ci(ar_out["results"]["AR-Logit"]["total_nll"], w_te_raw, fsu_codes[is_te])
    ar_mlp_ci = fsu_cluster_bootstrap_ci(ar_out["results"]["AR-MLP"]["total_nll"], w_te_raw, fsu_codes[is_te])

    # Save per-step comparison: Marginal vs Chow-Liu vs AR-Logit vs AR-MLP
    step_rows = []
    for s_l, s_m in zip(ar_out["results"]["AR-Logit"]["steps"], ar_out["results"]["AR-MLP"]["steps"]):
        col = s_l["col"]
        idx = base_cols.index(col)
        h_marg_te = float(marg_df.loc[marg_df["attribute"] == col, "H_w_test_bits"].iloc[0])
        h_cl_te = float(np.sum(w_te_norm * cl_node_nll_te[idx]))
        pa = cl_tree.parent[idx]
        step_rows.append({
            "step": s_l["step"],
            "attribute": col,
            "cardinality": s_l["k"],
            "cl_parent": base_cols[pa] if pa is not None else "ROOT",
            "H_marginal_te_bits": h_marg_te,
            "H_cl_te_bits": h_cl_te,
            "H_ar_logit_te_bits": s_l["ce_bits"],
            "H_ar_mlp_te_bits": s_m["ce_bits"],
        })
    pd.DataFrame(step_rows).to_csv(OUT_DIR / "autoregressive_steps.csv", index=False)
    print(f"  Held-out AR-Logit CE: {ar_logit_ci['estimate']:.4f} bits [{ar_logit_ci['ci_low']:.4f}, {ar_logit_ci['ci_high']:.4f}]")
    print(f"  Held-out AR-MLP   CE: {ar_mlp_ci['estimate']:.4f} bits [{ar_mlp_ci['ci_low']:.4f}, {ar_mlp_ci['ci_high']:.4f}]")

    # --- 5. Deterministic Information Bottleneck & Greedy MI Selection ---
    print("[5/6] Building discrete Y targets & running out-of-sample DIB + Greedy MI...")
    y_data = build_y_targets(Y_alloc[is_tr], Y_alloc[is_te], w_tr_norm, w_te_norm, k_arch=10)
    pd.DataFrame(y_data["arch_summary"]).to_csv(OUT_DIR / "archetypes_summary.csv", index=False)

    # Calibrated out-of-fold P(Y_arch | X) & held-out P(Y_arch | X)
    oof_arch, te_arch_probs = fit_calibrated_predictor_oof(
        X_tr_base, X_te_base, y_data["y_arch_tr"], w_tr_raw, fsu_codes[is_tr], n_classes=10
    )
    # Full-X held-out Bayes ceiling on Y_arch and continuous Y_alloc
    full_x_acc_arch = float(np.sum(w_te_norm[np.argmax(te_arch_probs, axis=1) == y_data["y_arch_te"]]))
    full_x_alloc_pred = te_arch_probs @ y_data["arch_centroids_tr"]
    y_mean_te = np.average(Y_alloc[is_te], axis=0, weights=w_te_norm)
    sst_te = np.sum(w_te_norm[:, None] * (Y_alloc[is_te] - y_mean_te[None, :]) ** 2)
    sse_full_x = np.sum(w_te_norm[:, None] * (Y_alloc[is_te] - full_x_alloc_pred) ** 2)
    full_x_r2_alloc = float(1.0 - sse_full_x / sst_te)
    full_x_jsd = float(np.sum(w_te_norm * compute_jsd_bits(Y_alloc[is_te] / 1440.0, full_x_alloc_pred / 1440.0)))

    betas = [0.8, 1.0, 1.2, 1.4, 1.7, 2.0, 2.5, 3.5, 5.0, 8.0, 12.0, 20.0, 40.0, 80.0, 150.0]
    dib_arch = run_dib_sweep(
        oof_arch, te_arch_probs,
        y_data["y_arch_tr"], y_data["y_arch_te"],
        Y_alloc[is_tr], Y_alloc[is_te],
        w_tr_norm, w_te_norm, fsu_codes[is_te], betas=betas, m_max=128, compute_ci=True,
        fsu_tr=fsu_codes[is_tr],
    )
    val_peak_row = max(dib_arch, key=lambda r: r.get("val_alloc_R2", -1e9))
    val_le6_candidates = [r for r in dib_arch if r.get("val_H_T_bits", 99.0) <= 6.2]
    val_le6_row = max(val_le6_candidates or dib_arch, key=lambda r: r.get("val_alloc_R2", -1e9))
    pd.DataFrame(dib_arch).to_csv(OUT_DIR / "ib_dib_curve.csv", index=False)

    # Secondary rule-based Y_dom target
    n_dom = int(max(y_data["y_dom_tr"].max(), y_data["y_dom_te"].max())) + 1
    oof_dom, te_dom_probs = fit_calibrated_predictor_oof(
        X_tr_base, X_te_base, y_data["y_dom_tr"], w_tr_raw, fsu_codes[is_tr], n_classes=n_dom
    )
    dib_dom = run_dib_sweep(
        oof_dom, te_dom_probs,
        y_data["y_dom_tr"], y_data["y_dom_te"],
        Y_alloc[is_tr], Y_alloc[is_te],
        w_tr_norm, w_te_norm, fsu_codes[is_te], betas=betas, m_max=128, compute_ci=False,
    )
    pd.DataFrame(dib_dom).to_csv(OUT_DIR / "ib_dib_dom_curve.csv", index=False)

    # Greedy attribute selection baseline
    greedy_rows = run_greedy_feature_selection(
        X_tr_base, X_te_base,
        y_data["y_arch_tr"], y_data["y_arch_te"],
        Y_alloc[is_tr], Y_alloc[is_te],
        w_tr_norm, w_te_norm, max_steps=12,
    )
    pd.DataFrame(greedy_rows).to_csv(OUT_DIR / "ib_greedy_curve.csv", index=False)

    # --- 6. Measured Encoding Coarsening & Raw-Bin Refinement Checks ---
    print("[6/6] Running encoding coarsening & raw-bin refinement checks...")
    X_coarse = build_coarsened_X(X_base)
    X_refined = build_refined_X(df, X_base, is_tr)
    encodings = {
        "Coarsened": X_coarse,
        "Baseline_26": X_base,
        "Refined": X_refined,
    }
    enc_summary_rows = []
    enc_ib_curves = {}

    for ename, X_enc in encodings.items():
        X_tr_e = X_enc.iloc[is_tr].reset_index(drop=True)
        X_te_e = X_enc.iloc[is_te].reset_index(drop=True)
        e_cols = list(X_enc.columns)
        e_cards = [int(X_enc[c].nunique()) for c in e_cols]
        h_max_e = sum(math.log2(k) for k in e_cards if k > 1)
        h_marg_e = sum(weighted_entropy_bits(X_enc[c].to_numpy(), w_full_norm) for c in e_cols)

        e_tr_int, e_te_int, _, e_cards_int = integerize_dataframe(X_tr_e, X_te_e)
        best_alpha_e, _ = tune_chow_liu_alpha(X_tr_e, w_tr_raw, fsu_codes[is_tr], [0.05, 0.25, 1.0, 5.0, 25.0])
        cl_e = WeightedChowLiuTree(alpha=best_alpha_e)
        cl_e.fit_structure(e_tr_int, w_tr_norm, e_cols, e_cards_int)
        cl_e.fit_parameters(e_tr_int, w_tr_norm, neff_tr)
        cl_e_nll, _ = cl_e.per_sample_neg_log2_prob(e_te_int)
        cl_e_ci = fsu_cluster_bootstrap_ci(cl_e_nll, w_te_raw, fsu_codes[is_te])

        if ename == "Baseline_26":
            oof_e, te_e = oof_arch, te_arch_probs
            dib_e = dib_arch
        else:
            oof_e, te_e = fit_calibrated_predictor_oof(
                X_tr_e, X_te_e, y_data["y_arch_tr"], w_tr_raw, fsu_codes[is_tr], n_classes=10
            )
            dib_e = run_dib_sweep(
                oof_e, te_e,
                y_data["y_arch_tr"], y_data["y_arch_te"],
                Y_alloc[is_tr], Y_alloc[is_te],
                w_tr_norm, w_te_norm, fsu_codes[is_te], betas=betas, m_max=128, compute_ci=False,
            )

        full_acc_e = float(np.sum(w_te_norm[np.argmax(te_e, axis=1) == y_data["y_arch_te"]]))
        pred_alloc_e = te_e @ y_data["arch_centroids_tr"]
        sse_e = np.sum(w_te_norm[:, None] * (Y_alloc[is_te] - pred_alloc_e) ** 2)
        r2_e = float(1.0 - sse_e / sst_te)
        _, te_direct_e = fit_eval_direct_hgbr_oof(X_tr_e, X_te_e, Y_alloc[is_tr], w_tr_raw, fsu_codes[is_tr])
        sse_dir_e = np.sum(w_te_norm[:, None] * (Y_alloc[is_te] - te_direct_e) ** 2)
        direct_r2_e = float(1.0 - sse_dir_e / sst_te)
        max_ib_mi = max(r["I_TY_bits"] for r in dib_e)
        under_10_mi = max((r["I_TY_bits"] for r in dib_e if r["H_T_bits"] <= 10.0), default=0.0)

        enc_ib_curves[ename] = dib_e
        enc_summary_rows.append({
            "encoding": ename,
            "n_attributes": len(e_cols),
            "N_raw_log10": h_max_e * math.log10(2),
            "H_max_bits": h_max_e,
            "H_indep_marginal_bits": h_marg_e,
            "H_cl_te_bits": cl_e_ci["estimate"],
            "H_cl_te_ci_low": cl_e_ci["ci_low"],
            "H_cl_te_ci_high": cl_e_ci["ci_high"],
            "full_X_arch_acc": full_acc_e,
            "full_X_alloc_R2": r2_e,
            "direct_HGBR_alloc_R2": direct_r2_e,
            "max_DIB_I_TY_bits": max_ib_mi,
            "DIB_I_TY_le10b_bits": under_10_mi,
        })
        print(f"  [Encoding: {ename:11s}] H_max={h_max_e:6.2f}b | H_marg={h_marg_e:5.2f}b | H_CL={cl_e_ci['estimate']:5.2f}b | ArchR2={r2_e:.4f} | DirectR2={direct_r2_e:.4f} | MaxIB={max_ib_mi:.4f}b")

    pd.DataFrame(enc_summary_rows).to_csv(OUT_DIR / "encoding_invariance.csv", index=False)

    # Save master JSON summary
    master = {
        "sample": {
            "n_full": int(len(df)),
            "n_train": int(is_tr.sum()),
            "n_test": int(is_te.sum()),
            "n_fsu_full": int(len(np.unique(fsu_codes))),
            "n_fsu_train": int(len(np.unique(fsu_codes[is_tr]))),
            "n_fsu_test": int(len(np.unique(fsu_codes[is_te]))),
            "n_hh_full": int(len(np.unique(hh_codes))),
            "n_hh_train": int(len(np.unique(hh_codes[is_tr]))),
            "n_hh_test": int(len(np.unique(hh_codes[is_te]))),
            "kish_neff_full": neff_full,
            "kish_neff_train": neff_tr,
            "kish_neff_test": neff_te,
            "sum_w_raw_full": float(np.sum(w_raw)),
            "unique_profiles_full": int(full_tuples.nunique()),
            "unique_profiles_train": int(tr_tuples.nunique()),
            "unique_profiles_test": int(te_tuples.nunique()),
            "test_exact_profile_overlap_weighted": te_overlap_rate,
            "H_emp_sample_plug_in_bits": h_emp_full,
        },
        "entropy_cascade": {
            "H_max_bits": float(marg_df["H_max_bits"].sum()),
            "N_raw_log10": float(marg_df["H_max_bits"].sum() * math.log10(2)),
            "H_indep_marginal_full_bits": float(marg_df["H_w_full_bits"].sum()),
            "H_indep_marginal_train_bits": float(marg_df["H_w_train_bits"].sum()),
            "H_indep_marginal_test_bits": float(marg_df["H_w_test_bits"].sum()),
            "chow_liu_alpha_selected": best_alpha,
            "chow_liu_alpha_cv": alpha_cv,
            "chow_liu_alpha_sensitivity_test": alpha_sens,
            "H_chow_liu_test_bits": cl_ci,
            "H_ar_logit_test_bits": ar_logit_ci,
            "H_ar_mlp_test_bits": ar_mlp_ci,
            "ar_mlp_unconverged_steps": ar_out["ar_mlp_unconverged_steps"],
            "ar_mlp_total_steps": ar_out["ar_mlp_total_steps"],
            "ar_eps_sensitivity_test": ar_out["eps_sensitivity"],
        },
        "y_targets": {
            "H_y_arch_test_bits": float(dib_arch[0]["H_Y_bits"]),
            "y_arch_k10_continuous_R2_test": float(y_data["arch_r2_te"]),
            "full_X_arch_acc_test": full_x_acc_arch,
            "full_X_alloc_R2_test": full_x_r2_alloc,
            "full_X_alloc_JSD_bits_test": full_x_jsd,
            "H_y_dom_test_bits": float(dib_dom[0]["H_Y_bits"]),
        },
        "dib_arch_curve": dib_arch,
        "dib_val_selected": {
            "val_selected_peak": val_peak_row,
            "val_selected_le6b": val_le6_row,
        },
        "leakage_audit": {
            "fsu_overlap": 0,
            "hh_overlap": 0,
            "person_overlap": 0,
            "cv_fsu_overlap": 0,
            "train_only_integerizer": True,
            "per_encoding_cl_alpha_cv": True,
            "dib_inner_val_selection": True,
            "seed": SEED,
        },
        "dib_dom_curve": dib_dom,
        "greedy_curve": greedy_rows,
        "encoding_summary": enc_summary_rows,
        "encoding_ib_curves": enc_ib_curves,
    }
    with open(OUT_DIR / "stage2_results.json", "w") as f:
        json.dump(master, f, indent=2)
    print(f"\n[DONE] Stage 2 results written to {OUT_DIR}/")


if __name__ == "__main__":
    main()
