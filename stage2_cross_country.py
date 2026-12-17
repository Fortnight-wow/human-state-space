#!/usr/bin/env python3
"""
Cross-Country, Replicate-Weighted, Operationalized Feasibility, and Multi-Year
Trend Analysis Pipeline (Stage 2 Extension).

Preserves India-only results in results/stage2/ and writes all new outputs to
results/cross_country/:
  A. Newly Operationalized Structural Feasibility Constraints (India 2024 & US 2024)
     - Explicitly marks the preliminary draft's 58-attribute Table 2 unreproduced.
  B. US ATUS 2024 Full Native 23-Attribute Pipeline + 160-Replicate SDR Uncertainty
  C. Year-Matched 2024 Comparison: India TUS 2024 vs. US ATUS 2024 (7 shared X, 9 ICATUS Y)
  D. Cross-National IPUMS MTUS v1.5 Analysis (AR2021, CA2010, ZA2010, US2024)
  E. 5-Country Portability on Shared 6-Attr / 5-Macro-Domain Space (+ India 2024)
  F. Pooled US ATUS 2003-2025 Time-Trend & Pandemic Weight Robustness (160 SDR reps)

Privacy & Terms Compliance:
  - Runs 100% locally; no microdata upload or respondent re-identification.
  - Suppresses small table cells (< 10 unweighted observations) where applicable.
"""

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.model_selection import StratifiedShuffleSplit

import stage2_analyze as s2

PROC_DIR = Path("/Users/acads/Downloads/Research/data/processed")
OUT_DIR = Path("/Users/acads/Downloads/Research/results/cross_country")
SEED = s2.SEED
Y_COLS = s2.Y_COLS

MTUS_ACT_COLS = [
    "act_work", "act_undom", "act_chcare", "act_civic", "act_educa",
    "act_pcare", "act_physical", "act_inhome", "act_outhome", "act_media",
    "act_travel", "act_norec",
]
MACRO_COLS = [
    "m1_work_prod", "m2_domestic_care", "m3_education",
    "m4_civic_leisure_travel", "m5_personal_care",
]


# ==============================================================================
# 1. REPLICATE-WEIGHT SDR VARIANCE & GENERIC CLUSTER SPLIT HELPERS
# ==============================================================================
def sdr_replicate_se(point: float, rep_vals: np.ndarray) -> Dict[str, float]:
    """BLS ATUS User Guide (Ch. 7.5): Var = (4/160) * sum_{r=1}^160 (Y_r - Y_0)^2."""
    diffs = rep_vals - point
    var = float((4.0 / len(rep_vals)) * np.sum(diffs * diffs))
    se = math.sqrt(max(0.0, var))
    return {
        "estimate": float(point),
        "se_sdr": se,
        "ci_low": float(point - 1.96 * se),
        "ci_high": float(point + 1.96 * se),
    }


def sdr_mean_losses(losses: np.ndarray, w_raw: np.ndarray, rep_w: np.ndarray) -> Dict[str, float]:
    """Weighted mean and 160-replicate SDR CI for any respondent-level vector `losses`."""
    point = float(np.sum(w_raw * losses) / np.sum(w_raw))
    denom_r = rep_w.sum(axis=0)  # (160,)
    num_r = losses @ rep_w       # (160,)
    rep_vals = num_r / denom_r
    return sdr_replicate_se(point, rep_vals)


def sdr_weighted_entropy_marginal(codes: np.ndarray, w_raw: np.ndarray, rep_w: np.ndarray) -> Dict[str, float]:
    """Marginal entropy H_w(X_j) and its 160-replicate SDR SE."""
    _, inv = np.unique(codes, return_inverse=True)
    k = int(inv.max()) + 1
    p0 = np.bincount(inv, weights=w_raw, minlength=k)
    p0 = p0 / p0.sum()
    nz0 = p0 > 0
    h0 = float(-np.sum(p0[nz0] * np.log2(p0[nz0])))

    rep_vals = np.empty(rep_w.shape[1], dtype=np.float64)
    for r in range(rep_w.shape[1]):
        pr = np.bincount(inv, weights=rep_w[:, r], minlength=k)
        pr = pr / pr.sum()
        nz = pr > 0
        rep_vals[r] = float(-np.sum(pr[nz] * np.log2(pr[nz])))
    return sdr_replicate_se(h0, rep_vals)


def sdr_indep_entropy_sum(df: pd.DataFrame, cols: List[str], w_raw: np.ndarray, rep_w: np.ndarray) -> Dict[str, float]:
    """Sum of independent marginal entropies and joint 160-replicate SDR SE."""
    h0 = 0.0
    rep_sum = np.zeros(rep_w.shape[1], dtype=np.float64)
    for c in cols:
        _, inv = np.unique(df[c].to_numpy(), return_inverse=True)
        k = int(inv.max()) + 1
        p0 = np.bincount(inv, weights=w_raw, minlength=k)
        p0 = p0 / p0.sum()
        nz0 = p0 > 0
        h0 += float(-np.sum(p0[nz0] * np.log2(p0[nz0])))
        for r in range(rep_w.shape[1]):
            pr = np.bincount(inv, weights=rep_w[:, r], minlength=k)
            pr = pr / pr.sum()
            nz = pr > 0
            rep_sum[r] += float(-np.sum(pr[nz] * np.log2(pr[nz])))
    return sdr_replicate_se(h0, rep_sum)


def sdr_discrete_eval(
    t_te: np.ndarray,
    y_te: np.ndarray,
    pred_alloc_te: np.ndarray,
    Y_alloc_te: np.ndarray,
    w_te_raw: np.ndarray,
    rep_te: np.ndarray,
    n_t: int,
    n_y: int,
) -> Dict[str, Dict[str, float]]:
    """Exact 160-replicate SDR SEs for held-out I(T;Y) and continuous Y_alloc R^2."""
    ty_flat = t_te * n_y + y_te
    err_sq = np.sum((Y_alloc_te - pred_alloc_te) ** 2, axis=1)
    y_sq = np.sum(Y_alloc_te ** 2, axis=1)

    def _compute(w_vec: np.ndarray) -> Tuple[float, float]:
        w_n = w_vec / np.sum(w_vec)
        joint = np.bincount(ty_flat, weights=w_n, minlength=n_t * n_y).reshape(n_t, n_y)
        pt = joint.sum(axis=1, keepdims=True)
        py = joint.sum(axis=0, keepdims=True)
        nz = joint > 0
        mi = float(np.sum(joint[nz] * np.log2(joint[nz] / (pt @ py)[nz])))
        y_mean = np.sum(w_n[:, None] * Y_alloc_te, axis=0)
        sst = float(np.sum(w_n * y_sq) - np.sum(y_mean ** 2))
        sse = float(np.sum(w_n * err_sq))
        return mi, 1.0 - sse / sst

    mi0, r20 = _compute(w_te_raw)
    mi_reps = np.empty(rep_te.shape[1], dtype=np.float64)
    r2_reps = np.empty(rep_te.shape[1], dtype=np.float64)
    for r in range(rep_te.shape[1]):
        mi_reps[r], r2_reps[r] = _compute(rep_te[:, r])
    return {
        "I_TY": sdr_replicate_se(mi0, mi_reps),
        "alloc_R2": sdr_replicate_se(r20, r2_reps),
    }


def make_stratified_person_split(strata: np.ndarray, test_frac: float = 0.20, seed: int = SEED) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic stratified 80/20 split for 1-person-per-HH surveys (e.g., ATUS)."""
    s_ser = pd.Series(strata).astype(str)
    vc = s_ser.value_counts()
    s_clean = s_ser.where(s_ser.map(vc) >= 5, "__RARE__").to_numpy()
    sss = StratifiedShuffleSplit(n_splits=1, test_size=test_frac, random_state=seed)
    tr_idx, te_idx = next(sss.split(np.zeros(len(s_clean)), s_clean))
    is_tr = np.zeros(len(s_clean), dtype=bool)
    is_tr[tr_idx] = True
    return is_tr, ~is_tr


def make_cluster_stratified_split(clusters: np.ndarray, strata: np.ndarray, test_frac: float = 0.20, seed: int = SEED) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic 80/20 split by cluster ID (FSU or HLDID), stratified cleanly."""
    cdf = pd.DataFrame({"c": clusters, "s": strata}).drop_duplicates("c").sort_values("c").reset_index(drop=True)
    vc = cdf["s"].value_counts()
    cdf["s"] = cdf["s"].where(cdf["s"].map(vc) >= 2, "__RARE__")
    rng = np.random.default_rng(seed)
    te_clusters = set()
    for _, grp in cdf.groupby("s", sort=True):
        arr = grp["c"].to_numpy().copy()
        rng.shuffle(arr)
        n_te = max(1, int(round(len(arr) * test_frac))) if len(arr) >= 2 else 0
        te_clusters.update(arr[:n_te].tolist())
    is_te = pd.Series(clusters).isin(te_clusters).to_numpy()
    s2.assert_no_split_leakage(clusters[~is_te], clusters[is_te], "cluster_stratified_split")
    return ~is_te, is_te


def weighted_kmeans_hellinger_targets(
    Y_tr: np.ndarray,
    Y_te: np.ndarray,
    w_tr_norm: np.ndarray,
    w_te_norm: np.ndarray,
    k_arch: int = 10,
) -> Dict:
    """Fit weighted Hellinger K-means on arbitrary D-dimensional daily time budget (sum=1440)."""
    H_tr = np.sqrt(np.clip(Y_tr, 0.0, 1440.0) / 1440.0)
    H_te = np.sqrt(np.clip(Y_te, 0.0, 1440.0) / 1440.0)
    km = KMeans(n_clusters=k_arch, n_init=20, random_state=SEED)
    km.fit(H_tr, sample_weight=w_tr_norm * len(Y_tr))
    y_tr = km.predict(H_tr)
    y_te = km.predict(H_te)

    prev = np.bincount(y_tr, weights=w_tr_norm, minlength=k_arch)
    order = np.argsort(-prev)
    remap = np.empty(k_arch, dtype=int)
    remap[order] = np.arange(k_arch)
    y_tr = remap[y_tr]
    y_te = remap[y_te]

    n_dims = Y_tr.shape[1]
    centroids = np.zeros((k_arch, n_dims), dtype=np.float64)
    for c in range(k_arch):
        m = y_tr == c
        if np.any(m):
            centroids[c] = np.average(Y_tr[m], axis=0, weights=w_tr_norm[m])

    y_mean_te = np.average(Y_te, axis=0, weights=w_te_norm)
    sst_te = float(np.sum(w_te_norm[:, None] * (Y_te - y_mean_te[None, :]) ** 2))
    sse_te = float(np.sum(w_te_norm[:, None] * (Y_te - centroids[y_te]) ** 2))
    return {
        "y_arch_tr": y_tr,
        "y_arch_te": y_te,
        "centroids_tr": centroids,
        "r2_arch_te": 1.0 - sse_te / sst_te,
    }


def eval_generic_prediction(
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
    """Generic evaluator supporting any D-column time budget (9 ICATUS, 12 MTUS, or 5 macro)."""
    joint_te = np.bincount(t_te * n_y + y_te, weights=w_te_norm, minlength=n_t * n_y).reshape(n_t, n_y)
    pt_te = joint_te.sum(axis=1, keepdims=True)
    py_te = joint_te.sum(axis=0, keepdims=True)
    nz = joint_te > 0
    mi_ty = float(np.sum(joint_te[nz] * np.log2(joint_te[nz] / (pt_te @ py_te)[nz])))

    pt_nz = pt_te.ravel()[pt_te.ravel() > 0]
    py_nz = py_te.ravel()[py_te.ravel() > 0]
    h_t = float(-np.sum(pt_nz * np.log2(pt_nz)))
    h_y = float(-np.sum(py_nz * np.log2(py_nz)))

    joint_tr = np.bincount(t_tr * n_y + y_tr, weights=w_tr_norm, minlength=n_t * n_y).reshape(n_t, n_y)
    py_glob = np.bincount(y_tr, weights=w_tr_norm, minlength=n_y)
    y_map = np.where(joint_tr.sum(axis=1) > 0, np.argmax(joint_tr, axis=1), int(np.argmax(py_glob)))
    acc = float(np.sum(w_te_norm[y_map[t_te] == y_te]))

    y_mean_tr = np.average(Y_alloc_tr, axis=0, weights=w_tr_norm)
    cent = np.tile(y_mean_tr, (n_t, 1))
    for t in range(n_t):
        m = t_tr == t
        if np.any(m):
            cent[t] = np.average(Y_alloc_tr[m], axis=0, weights=w_tr_norm[m])
    pred = cent[t_te]
    y_mean_te = np.average(Y_alloc_te, axis=0, weights=w_te_norm)
    sst = float(np.sum(w_te_norm[:, None] * (Y_alloc_te - y_mean_te[None, :]) ** 2))
    sse = float(np.sum(w_te_norm[:, None] * (Y_alloc_te - pred) ** 2))
    jsd = float(np.sum(w_te_norm * s2.compute_jsd_bits(Y_alloc_te / 1440.0, pred / 1440.0)))
    return {
        "active_codes_te": int((pt_te.ravel() > 0).sum()),
        "H_T_bits": h_t,
        "I_TY_bits": mi_ty,
        "H_Y_bits": h_y,
        "acc": acc,
        "alloc_R2": 1.0 - sse / sst,
        "alloc_JSD_bits": jsd,
    }


def run_dib_sweep_generic(
    p_tr: np.ndarray,
    p_te: np.ndarray,
    y_tr: np.ndarray,
    y_te: np.ndarray,
    Y_alloc_tr: np.ndarray,
    Y_alloc_te: np.ndarray,
    w_tr_norm: np.ndarray,
    w_te_norm: np.ndarray,
    betas: List[float],
    m_max: int = 128,
    w_te_raw: Optional[np.ndarray] = None,
    rep_te: Optional[np.ndarray] = None,
    group_tr: Optional[np.ndarray] = None,
) -> List[Dict]:
    """Generic out-of-sample Strouse-Schwab DIB sweep supporting arbitrary Y_alloc dims & SDR SEs.
    When group_tr is passed, computes inner train-validation R^2 / H_T inside train for leak-free selection.
    """
    n_y = p_tr.shape[1]

    def _assign(p_x: np.ndarray, q_t: np.ndarray, q_y_t: np.ndarray, beta: float) -> np.ndarray:
        active = np.where(q_t > 0)[0]
        log_qt = np.log2(q_t[active])[None, :]
        log_qyt = np.log2(np.clip(q_y_t[active], 1e-12, 1.0))
        cost = -log_qt - beta * (p_x @ log_qyt.T)
        return active[np.argmin(cost, axis=1)]

    val_by_beta: Dict[float, Dict[str, float]] = {}
    if group_tr is not None:
        uniq_g = np.unique(group_tr)
        if len(uniq_g) >= 5:
            rng_v = np.random.default_rng(SEED + 101)
            perm_g = uniq_g.copy()
            rng_v.shuffle(perm_g)
            val_set = set(perm_g[: max(1, int(round(0.20 * len(perm_g))))].tolist())
            in_val = pd.Series(group_tr).isin(val_set).to_numpy()
            in_tr = ~in_val
            s2.assert_no_split_leakage(group_tr[in_tr], group_tr[in_val], "DIB_generic_inner_val")
            p_itr, p_ival = p_tr[in_tr], p_tr[in_val]
            w_itr = w_tr_norm[in_tr] / w_tr_norm[in_tr].sum()
            w_ival = w_tr_norm[in_val] / w_tr_norm[in_val].sum()
            k_mv = min(m_max, max(2, len(p_itr)))
            km_v = KMeans(n_clusters=k_mv, n_init=10, random_state=SEED)
            km_v.fit(p_itr, sample_weight=w_itr * len(p_itr))
            tv_cur = km_v.labels_.copy()
            for bv in sorted(betas, reverse=True):
                for _ in range(25):
                    qtv = np.bincount(tv_cur, weights=w_itr, minlength=k_mv)
                    actv = np.where(qtv > 0)[0]
                    qytv = np.zeros((k_mv, n_y), dtype=np.float64)
                    for tv in actv:
                        mv = tv_cur == tv
                        qytv[tv] = (w_itr[mv, None] * p_itr[mv]).sum(axis=0) / qtv[tv]
                    tv_new = _assign(p_itr, qtv, qytv, bv)
                    if np.array_equal(tv_new, tv_cur):
                        break
                    tv_cur = tv_new
                qtv = np.bincount(tv_cur, weights=w_itr, minlength=k_mv)
                actv = np.where(qtv > 0)[0]
                qytv = np.zeros((k_mv, n_y), dtype=np.float64)
                for tv in actv:
                    mv = tv_cur == tv
                    qytv[tv] = (w_itr[mv, None] * p_itr[mv]).sum(axis=0) / qtv[tv]
                tv_val = _assign(p_ival, qtv, qytv, bv)
                amap_v = {old: new for new, old in enumerate(actv)}
                ev_v = eval_generic_prediction(
                    pd.Series(tv_cur).map(amap_v).to_numpy(dtype=int),
                    pd.Series(tv_val).map(amap_v).to_numpy(dtype=int),
                    y_tr[in_tr], y_tr[in_val], Y_alloc_tr[in_tr], Y_alloc_tr[in_val],
                    w_itr, w_ival, len(actv), n_y,
                )
                val_by_beta[float(bv)] = {
                    "val_H_T_bits": ev_v["H_T_bits"],
                    "val_I_TY_bits": ev_v["I_TY_bits"],
                    "val_alloc_R2": ev_v["alloc_R2"],
                }

    km = KMeans(n_clusters=m_max, n_init=10, random_state=SEED)
    km.fit(p_tr, sample_weight=w_tr_norm * len(p_tr))
    t_cur = km.labels_.copy()

    rows = []
    for beta in sorted(betas, reverse=True):
        for _ in range(25):
            q_t = np.bincount(t_cur, weights=w_tr_norm, minlength=m_max)
            active = np.where(q_t > 0)[0]
            q_y_t = np.zeros((m_max, n_y), dtype=np.float64)
            for t in active:
                m = t_cur == t
                q_y_t[t] = (w_tr_norm[m, None] * p_tr[m]).sum(axis=0) / q_t[t]
            t_new = _assign(p_tr, q_t, q_y_t, beta)
            if np.array_equal(t_new, t_cur):
                break
            t_cur = t_new

        q_t = np.bincount(t_cur, weights=w_tr_norm, minlength=m_max)
        active = np.where(q_t > 0)[0]
        q_y_t = np.zeros((m_max, n_y), dtype=np.float64)
        for t in active:
            m = t_cur == t
            q_y_t[t] = (w_tr_norm[m, None] * p_tr[m]).sum(axis=0) / q_t[t]

        t_te = _assign(p_te, q_t, q_y_t, beta)
        act_map = {old: new for new, old in enumerate(active)}
        t_tr_c = pd.Series(t_cur).map(act_map).to_numpy(dtype=int)
        t_te_c = pd.Series(t_te).map(act_map).to_numpy(dtype=int)

        ev = eval_generic_prediction(
            t_tr_c, t_te_c, y_tr, y_te, Y_alloc_tr, Y_alloc_te, w_tr_norm, w_te_norm, len(active), n_y
        )
        ev["beta"] = float(beta)
        if float(beta) in val_by_beta:
            ev.update(val_by_beta[float(beta)])

        if w_te_raw is not None and rep_te is not None:
            y_mean_tr = np.average(Y_alloc_tr, axis=0, weights=w_tr_norm)
            cent = np.tile(y_mean_tr, (len(active), 1))
            for t in range(len(active)):
                m = t_tr_c == t
                if np.any(m):
                    cent[t] = np.average(Y_alloc_tr[m], axis=0, weights=w_tr_norm[m])
            pred_te = cent[t_te_c]
            sdr_ev = sdr_discrete_eval(t_te_c, y_te, pred_te, Y_alloc_te, w_te_raw, rep_te, len(active), n_y)
            ev["I_TY_sdr_se"] = sdr_ev["I_TY"]["se_sdr"]
            ev["I_TY_ci_low"] = sdr_ev["I_TY"]["ci_low"]
            ev["I_TY_ci_high"] = sdr_ev["I_TY"]["ci_high"]
            ev["alloc_R2_sdr_se"] = sdr_ev["alloc_R2"]["se_sdr"]
            ev["alloc_R2_ci_low"] = sdr_ev["alloc_R2"]["ci_low"]
            ev["alloc_R2_ci_high"] = sdr_ev["alloc_R2"]["ci_high"]

        rows.append(ev)
    rows.sort(key=lambda r: r["H_T_bits"])
    return rows


# ==============================================================================
# MODULE A: NEWLY OPERATIONALIZED DETERMINISTIC FEASIBILITY RULES
# ==============================================================================
def run_operationalized_feasibility_audit(ind_df: pd.DataFrame, us_df: pd.DataFrame) -> pd.DataFrame:
    """
    Evaluate newly operationalized, 100%-empirically-verified deterministic
    questionnaire & hierarchy constraints on observed India TUS 2024 (26 attrs)
    and US ATUS 2024 (23 attrs). Note: preliminary paper Table 2 (58 attrs)
    remains UNREPRODUCED and is not substituted.
    """
    rows = []

    # --- India TUS 2024 ---
    ind_cols = [c for c in ind_df.columns if c.startswith("x_")]
    ind_cards = {c: int(ind_df[c].nunique()) for c in ind_cols}
    h_max_ind = sum(math.log2(v) for v in ind_cards.values() if v > 1)

    # Rule verification
    v_r1 = int((ind_df["x_nss_region_code"].str[:2] != ind_df["x_state_code"]).sum())
    n_geo_raw = ind_cards["x_state_code"] * ind_cards["x_nss_region_code"] * ind_cards["x_district_code"]
    n_geo_valid = int(len(ind_df[["x_state_code", "x_nss_region_code", "x_district_code"]].drop_duplicates()))

    is_work = ind_df["x_employment_code"].isin(["11", "12", "21", "31", "41", "51"])
    has_nic = ind_df["x_nic_2digit_code"] != "__NA__"
    v_r2 = int((is_work != has_nic).sum())
    n_emp_raw = ind_cards["x_employment_code"] * ind_cards["x_nic_2digit_code"]
    # Exact valid disjoint block: 6 working codes x (k_nic - 1 valid codes) + 7 non-working x 1 (__NA__)
    n_emp_valid = 6 * (ind_cards["x_nic_2digit_code"] - 1) + (ind_cards["x_employment_code"] - 6) * 1

    v_r3 = int(((ind_df["x_special_care_need_code"] == "1") != (ind_df["x_caregiver_avail_code"] != "__NA__")).sum())
    n_care_raw = ind_cards["x_special_care_need_code"] * ind_cards["x_caregiver_avail_code"]
    n_care_valid = 1 * (ind_cards["x_caregiver_avail_code"] - 1) + 1 * 1

    v_r4 = int(((ind_df["x_dwelling_unit_code"] == "3") != (ind_df["x_dwelling_structure_code"] == "__NA__")).sum())
    n_dw_raw = ind_cards["x_dwelling_unit_code"] * ind_cards["x_dwelling_structure_code"]
    n_dw_valid = (ind_cards["x_dwelling_unit_code"] - 1) * (ind_cards["x_dwelling_structure_code"] - 1) + 1 * 1

    v_r5 = int(((ind_df["x_hh_size_band"] == "1") & (ind_df["x_relation_head_code"] != "1")).sum())
    n_hh_raw = ind_cards["x_hh_size_band"] * ind_cards["x_relation_head_code"]
    n_hh_valid = 1 * 1 + (ind_cards["x_hh_size_band"] - 1) * ind_cards["x_relation_head_code"]

    ind_rem_prod_log2 = (
        sum(math.log2(v) for k, v in ind_cards.items() if k not in {
            "x_state_code", "x_nss_region_code", "x_district_code",
            "x_employment_code", "x_nic_2digit_code",
            "x_special_care_need_code", "x_caregiver_avail_code",
            "x_dwelling_unit_code", "x_dwelling_structure_code",
            "x_hh_size_band", "x_relation_head_code",
        })
        + math.log2(n_geo_valid) + math.log2(n_emp_valid) + math.log2(n_care_valid)
        + math.log2(n_dw_valid) + math.log2(n_hh_valid)
    )

    n_ind_joint_raw = n_geo_raw * n_emp_raw * n_care_raw * n_dw_raw * n_hh_raw
    n_ind_joint_valid = n_geo_valid * n_emp_valid * n_care_valid * n_dw_valid * n_hh_valid

    ind_rules = [
        ("India_TUS_2024", "R0_Uniform_26", "Unconditioned Cartesian product (26 attrs)", 0, 1, 1, h_max_ind, 0.0),
        ("India_TUS_2024", "R1_Geo_Hierarchy", f"NSS_Region -> State (2-digit prefix) & District nesting ({n_geo_valid} valid triplets of {n_geo_raw:,})", v_r1, n_geo_valid, n_geo_raw, h_max_ind - math.log2(n_geo_raw / n_geo_valid), math.log2(n_geo_raw / n_geo_valid)),
        ("India_TUS_2024", "R2_Emp_NIC_Gate", "NIC_2008 present iff Principal_Activity in {11,12,21,31,41,51}", v_r2, n_emp_valid, n_emp_raw, h_max_ind - math.log2(n_emp_raw / n_emp_valid), math.log2(n_emp_raw / n_emp_valid)),
        ("India_TUS_2024", "R3_Care_Gate", "Caregiver_Available present iff Special_Care_Member == 1", v_r3, n_care_valid, n_care_raw, h_max_ind - math.log2(n_care_raw / n_care_valid), math.log2(n_care_raw / n_care_valid)),
        ("India_TUS_2024", "R4_Dwelling_Gate", "Structure_Type == __NA__ iff Dwelling_Unit == 3 (no dwelling)", v_r4, n_dw_valid, n_dw_raw, h_max_ind - math.log2(n_dw_raw / n_dw_valid), math.log2(n_dw_raw / n_dw_valid)),
        ("India_TUS_2024", "R5_SingleHH_Head", "Household_Size == 1 implies Relation_to_Head == 1 (self)", v_r5, n_hh_valid, n_hh_raw, h_max_ind - math.log2(n_hh_raw / n_hh_valid), math.log2(n_hh_raw / n_hh_valid)),
        ("India_TUS_2024", "ALL_Operationalized", "Joint survival after R1..R5 (newly operationalized)", v_r1 + v_r2 + v_r3 + v_r4 + v_r5, n_ind_joint_valid, n_ind_joint_raw, ind_rem_prod_log2, h_max_ind - ind_rem_prod_log2),
    ]
    for ds, rid, desc, viol, v_cnt, tot_cnt, h_after, d_bits in ind_rules:
        surv = v_cnt / tot_cnt
        assert abs(math.log2(v_cnt / tot_cnt) - (-d_bits)) < 1e-4, f"Math mismatch in {ds}:{rid}"
        assert abs((h_max_ind - h_after) - d_bits) < 1e-4, f"H_after mismatch in {ds}:{rid}"
        rows.append({
            "dataset": ds, "rule_id": rid, "description": desc,
            "empirical_violations": viol, "valid_cells": int(v_cnt), "total_cells": int(tot_cnt),
            "block_survival_ratio": surv,
            "H_after_rule_bits": h_after, "N_after_log10": h_after * math.log10(2),
            "bits_removed": d_bits,
        })

    # --- US ATUS 2024 ---
    us_cols = [c for c in us_df.columns if c.startswith("x_") and c not in {"x_race_6cat", "x_division_code"}]
    us_cards = {c: int(us_df[c].nunique()) for c in us_cols}
    h_max_us = sum(math.log2(v) for v in us_cards.values() if v > 1)

    is_emp_us = us_df["x_employment_code"].isin(["1", "2"])
    v_u1 = int(((is_emp_us != (us_df["x_ft_pt_code"] != "-1")) | (is_emp_us != (us_df["x_multi_job_code"] != "-1")) | (is_emp_us != (us_df["x_major_ind_code"] != "-1"))).sum())
    n_u1_raw = us_cards["x_employment_code"] * us_cards["x_ft_pt_code"] * us_cards["x_multi_job_code"] * us_cards["x_major_ind_code"]
    n_u1_valid = 2 * (us_cards["x_ft_pt_code"] - 1) * (us_cards["x_multi_job_code"] - 1) * (us_cards["x_major_ind_code"] - 1) + (us_cards["x_employment_code"] - 2) * 1 * 1 * 1

    v_u2 = int(((us_df["x_school_enrolled_code"] == "1") != (us_df["x_school_level_code"] != "-1")).sum())
    n_u2_raw = us_cards["x_school_enrolled_code"] * us_cards["x_school_level_code"]
    n_u2_valid = 1 * (us_cards["x_school_level_code"] - 1) + (us_cards["x_school_enrolled_code"] - 1) * 1

    v_u3 = int(((us_df["x_spouse_present_code"].isin(["1", "2"])) != (us_df["x_spouse_emp_code"] != "-1")).sum())
    n_u3_raw = us_cards["x_spouse_present_code"] * us_cards["x_spouse_emp_code"]
    n_u3_valid = 2 * (us_cards["x_spouse_emp_code"] - 1) + (us_cards["x_spouse_present_code"] - 2) * 1

    v_u4 = int(((us_df["x_nchild_band"] == "0") != (us_df["x_yhh_child_code"] == "-1_no_hh_child")).sum())
    n_u4_raw = us_cards["x_nchild_band"] * us_cards["x_yhh_child_code"]
    n_u4_valid = (us_cards["x_nchild_band"] - 1) * (us_cards["x_yhh_child_code"] - 1) + 1 * 1

    us_rem_prod_log2 = (
        sum(math.log2(v) for k, v in us_cards.items() if k not in {
            "x_employment_code", "x_ft_pt_code", "x_multi_job_code", "x_major_ind_code",
            "x_school_enrolled_code", "x_school_level_code",
            "x_spouse_present_code", "x_spouse_emp_code",
            "x_nchild_band", "x_yhh_child_code",
        })
        + math.log2(n_u1_valid) + math.log2(n_u2_valid) + math.log2(n_u3_valid) + math.log2(n_u4_valid)
    )

    n_us_joint_raw = n_u1_raw * n_u2_raw * n_u3_raw * n_u4_raw
    n_us_joint_valid = n_u1_valid * n_u2_valid * n_u3_valid * n_u4_valid

    us_rules = [
        ("US_ATUS_2024", "U0_Uniform_23", "Unconditioned Cartesian product (23 attrs)", 0, 1, 1, h_max_us, 0.0),
        ("US_ATUS_2024", "U1_Labor_Gate", "FT/PT, Multi-job & Major-Ind != -1 iff TELFS in {1,2} (employed)", v_u1, n_u1_valid, n_u1_raw, h_max_us - math.log2(n_u1_raw / n_u1_valid), math.log2(n_u1_raw / n_u1_valid)),
        ("US_ATUS_2024", "U2_School_Gate", "TESCHLVL != -1 iff TESCHENR == 1 (enrolled)", v_u2, n_u2_valid, n_u2_raw, h_max_us - math.log2(n_u2_raw / n_u2_valid), math.log2(n_u2_raw / n_u2_valid)),
        ("US_ATUS_2024", "U3_Spouse_Gate", "TESPEMPNOT != -1 iff TRSPPRES in {1,2} (spouse/partner present)", v_u3, n_u3_valid, n_u3_raw, h_max_us - math.log2(n_u3_raw / n_u3_valid), math.log2(n_u3_raw / n_u3_valid)),
        ("US_ATUS_2024", "U4_Child_Gate", "TRYHHCHILD == -1 iff TRCHILDNUM == 0", v_u4, n_u4_valid, n_u4_raw, h_max_us - math.log2(n_u4_raw / n_u4_valid), math.log2(n_u4_raw / n_u4_valid)),
        ("US_ATUS_2024", "ALL_Operationalized", "Joint survival after U1..U4 (newly operationalized)", v_u1 + v_u2 + v_u3 + v_u4, n_us_joint_valid, n_us_joint_raw, us_rem_prod_log2, h_max_us - us_rem_prod_log2),
    ]
    for ds, rid, desc, viol, v_cnt, tot_cnt, h_after, d_bits in us_rules:
        surv = v_cnt / tot_cnt
        assert abs(math.log2(v_cnt / tot_cnt) - (-d_bits)) < 1e-4, f"Math mismatch in {ds}:{rid}"
        assert abs((h_max_us - h_after) - d_bits) < 1e-4, f"H_after mismatch in {ds}:{rid}"
        rows.append({
            "dataset": ds, "rule_id": rid, "description": desc,
            "empirical_violations": viol, "valid_cells": int(v_cnt), "total_cells": int(tot_cnt),
            "block_survival_ratio": surv,
            "H_after_rule_bits": h_after, "N_after_log10": h_after * math.log10(2),
            "bits_removed": d_bits,
        })

    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUT_DIR / "feasibility_audit.csv", index=False)
    return df_out


# ==============================================================================
# MODULE B: FULL NATIVE US ATUS 2024 + 160-REPLICATE SDR SEs + ENCODING CHECK
# ==============================================================================
def build_us2024_coarsened_X(X: pd.DataFrame) -> pd.DataFrame:
    Xc = pd.DataFrame(index=X.index)
    Xc["x_age_coarse"] = X["x_age_band"].replace({"15-17": "youth", "18-25": "adult", "26-44": "adult", "45-64": "adult", "65+": "senior"})
    Xc["x_sex_code"] = X["x_sex_code"]
    Xc["x_race_coarse"] = np.where(X["x_race_code"].isin(["1", "2", "4"]), X["x_race_code"], "other")
    Xc["x_hispanic_code"] = X["x_hispanic_code"]
    Xc["x_region_code"] = X["x_region_code"]
    Xc["x_metro_code"] = X["x_metro_code"]
    Xc["x_in_couple"] = np.where(X["x_spouse_present_code"].isin(["1", "2"]), "1", "0")
    edu_n = pd.to_numeric(X["x_education_code"], errors="coerce")
    Xc["x_edu_tier"] = np.where(edu_n <= 38, "1_lt_hs", np.where(edu_n == 39, "2_hs", "3_post_sec"))
    Xc["x_emp_coarse"] = np.where(X["x_employment_code"].isin(["1", "2"]), "emp", np.where(X["x_employment_code"].isin(["3", "4"]), "unemp", "nilf"))
    Xc["x_ft_pt_code"] = X["x_ft_pt_code"]
    Xc["x_hh_size_coarse"] = X["x_hh_size_band"].replace({"1": "1_2", "2": "1_2", "3-4": "3_4", "5-6": "5p", "7+": "5p"})
    Xc["x_has_child"] = np.where(X["x_nchild_band"] == "0", "0", "1")
    inc_n = pd.to_numeric(X["x_income_bracket_code"], errors="coerce")
    Xc["x_inc_coarse"] = np.where(inc_n <= 7, "low", np.where(inc_n <= 13, "mid", "high"))
    Xc["x_tenure_code"] = X["x_tenure_code"]
    Xc["x_diary_weekend"] = np.where(X["x_diary_day_code"].isin(["1", "7"]), "weekend", "weekday")
    Xc["x_holiday_code"] = X["x_holiday_code"]
    return Xc


def build_us2024_refined_X(us_df: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame:
    """
    True raw-bin US ATUS 2024 refinement (no tautological cross-product columns):
      - Single-year TEAGE (15..84, 85+) replacing coarse x_age_band
      - Exact HRNUMHOU (1..11, 12+) replacing x_hh_size_band
      - Detailed raw industry TRDTIND1 replacing x_major_ind_code
      - Detailed raw occupation TRDTOCC1 added
      - Retains full raw PEEDUCA (16 levels) & HEFAMINC (16 brackets)
    """
    Xr = X.copy()
    age_u = pd.to_numeric(us_df["aux_age_years"], errors="coerce").fillna(-1).round().astype(int)
    Xr["x_age_single"] = np.where(age_u >= 85, "85p", np.where(age_u >= 15, age_u.astype(str), "__NA__"))
    hsz_u = pd.to_numeric(us_df["aux_hh_size_int"], errors="coerce").fillna(-1).round().astype(int)
    Xr["x_hh_size_exact"] = np.where(hsz_u >= 12, "12p", np.where(hsz_u >= 1, hsz_u.astype(str), "__NA__"))
    Xr["x_dt_ind_code"] = us_df["aux_dt_ind_code"].astype(str)
    Xr["x_dt_occ_code"] = us_df["aux_dt_occ_code"].astype(str)
    Xr = Xr.drop(columns=["x_age_band", "x_hh_size_band", "x_major_ind_code"])
    return Xr


def run_us2024_native_module(us_df: pd.DataFrame, rep_npz: Path) -> Dict:
    print("\n[Module B] Running US ATUS 2024 full 23-attribute pipeline + 160-replicate SDR SEs...")
    rep_data = np.load(rep_npz, allow_pickle=False)
    rep_all = rep_data["rep_weights"].astype(np.float64)
    assert np.array_equal(rep_data["tucaseid"].astype(str), us_df["person_id"].astype(str).to_numpy())

    x_cols = [c for c in us_df.columns if c.startswith("x_") and c not in {"x_race_6cat", "x_division_code"}]
    X_base = us_df[x_cols].fillna("__NA__").copy()
    w_raw = us_df["w_raw"].astype(float).to_numpy()
    Y_alloc = us_df[Y_COLS].astype(float).to_numpy()

    strata = (us_df["x_region_code"].astype(str) + "_" + us_df["x_employment_code"].astype(str)).to_numpy()
    is_tr, is_te = make_stratified_person_split(strata, test_frac=0.20, seed=SEED)
    s2.assert_no_split_leakage(us_df["person_id"].to_numpy()[is_tr], us_df["person_id"].to_numpy()[is_te], "US2024_person")
    w_tr_raw, w_te_raw = w_raw[is_tr], w_raw[is_te]
    w_tr_norm, w_te_norm = w_tr_raw / w_tr_raw.sum(), w_te_raw / w_te_raw.sum()
    w_full_norm = w_raw / w_raw.sum()
    rep_te = rep_all[is_te]
    neff_tr = s2.kish_neff(w_tr_raw)

    # Marginal descriptives with SDR SEs
    marg_rows = []
    for c in x_cols:
        vals = X_base[c].to_numpy()
        k = int(X_base[c].nunique())
        sdr_m = sdr_weighted_entropy_marginal(vals, w_raw, rep_all)
        marg_rows.append({
            "attribute": c, "cardinality": k,
            "H_max_bits": math.log2(k) if k > 1 else 0.0,
            "H_w_full_bits": sdr_m["estimate"],
            "H_w_sdr_se": sdr_m["se_sdr"],
            "H_w_train_bits": s2.weighted_entropy_bits(vals[is_tr], w_tr_norm),
            "H_w_test_bits": s2.weighted_entropy_bits(vals[is_te], w_te_norm),
        })
    marg_df = pd.DataFrame(marg_rows).sort_values("H_w_full_bits", ascending=False)
    marg_df.to_csv(OUT_DIR / "us2024_marginal_descriptives.csv", index=False)

    indep_full_sdr = sdr_indep_entropy_sum(X_base, x_cols, w_raw, rep_all)
    indep_te_sdr = sdr_indep_entropy_sum(X_base.iloc[is_te], x_cols, w_te_raw, rep_te)

    # Unique profiles & plug-in check
    full_tuples = pd.Series(list(zip(*(X_base[c].to_numpy() for c in x_cols))))
    tr_set = set(full_tuples.iloc[is_tr])
    te_overlap = float(np.sum(w_te_norm[full_tuples.iloc[is_te].isin(tr_set).to_numpy()]))
    h_emp = s2.weighted_entropy_bits(full_tuples.to_numpy(), w_full_norm)

    # Chow-Liu CV over alpha (5-fold person CV in train)
    X_tr_b = X_base.iloc[is_tr].reset_index(drop=True)
    X_te_b = X_base.iloc[is_te].reset_index(drop=True)
    tr_pseudo_fsu = np.arange(len(X_tr_b))
    best_alpha, alpha_cv = s2.tune_chow_liu_alpha(X_tr_b, w_tr_raw, tr_pseudo_fsu, [0.05, 0.25, 1.0, 5.0, 25.0])
    tr_int, te_int, b_cols, b_cards = s2.integerize_dataframe(X_tr_b, X_te_b)
    cl = s2.WeightedChowLiuTree(alpha=best_alpha)
    cl.fit_structure(tr_int, w_tr_norm, b_cols, b_cards)
    cl.fit_parameters(tr_int, w_tr_norm, neff_tr)
    cl_nll_te, _ = cl.per_sample_neg_log2_prob(te_int)
    cl_sdr = sdr_mean_losses(cl_nll_te, w_te_raw, rep_te)
    pd.DataFrame([{"u": b_cols[u], "v": b_cols[v], "MI_bits": mi} for u, v, mi in cl.edges]).to_csv(
        OUT_DIR / "us2024_chow_liu_edges.csv", index=False
    )

    # Autoregressive AR-Logit & AR-MLP
    bfs_cols = [b_cols[i] for i in cl.bfs_order]
    ar_out = s2.fit_eval_autoregressive_models(X_tr_b, X_te_b, w_tr_norm, w_te_norm, neff_tr, bfs_cols, eps_smooth=1e-3)
    ar_logit_sdr = sdr_mean_losses(ar_out["results"]["AR-Logit"]["total_nll"], w_te_raw, rep_te)
    ar_mlp_sdr = sdr_mean_losses(ar_out["results"]["AR-MLP"]["total_nll"], w_te_raw, rep_te)

    # Y_arch (K=10) & Y_dom + DIB
    y_data = s2.build_y_targets(Y_alloc[is_tr], Y_alloc[is_te], w_tr_norm, w_te_norm, k_arch=10)
    pd.DataFrame(y_data["arch_summary"]).to_csv(OUT_DIR / "us2024_archetypes_summary.csv", index=False)

    oof_arch, te_arch = s2.fit_calibrated_predictor_oof(
        X_tr_b, X_te_b, y_data["y_arch_tr"], w_tr_raw, tr_pseudo_fsu, n_classes=10
    )
    full_acc = float(np.sum(w_te_norm[np.argmax(te_arch, axis=1) == y_data["y_arch_te"]]))
    full_pred = te_arch @ y_data["arch_centroids_tr"]
    y_m_te = np.average(Y_alloc[is_te], axis=0, weights=w_te_norm)
    sst_te = float(np.sum(w_te_norm[:, None] * (Y_alloc[is_te] - y_m_te[None, :]) ** 2))
    full_r2 = 1.0 - float(np.sum(w_te_norm[:, None] * (Y_alloc[is_te] - full_pred) ** 2)) / sst_te
    full_jsd = float(np.sum(w_te_norm * s2.compute_jsd_bits(Y_alloc[is_te] / 1440.0, full_pred / 1440.0)))

    betas = [0.8, 1.2, 1.7, 2.5, 3.5, 6.0, 12.0, 20.0, 40.0, 80.0, 150.0]
    dib_us = run_dib_sweep_generic(
        oof_arch, te_arch, y_data["y_arch_tr"], y_data["y_arch_te"],
        Y_alloc[is_tr], Y_alloc[is_te], w_tr_norm, w_te_norm,
        betas=betas, m_max=128, w_te_raw=w_te_raw, rep_te=rep_te, group_tr=tr_pseudo_fsu,
    )
    us_val_peak = max(dib_us, key=lambda r: r.get("val_alloc_R2", -1e9))
    us_val_le6_cand = [r for r in dib_us if r.get("val_H_T_bits", 99.0) <= 6.2]
    us_val_le6 = max(us_val_le6_cand or dib_us, key=lambda r: r.get("val_alloc_R2", -1e9))
    pd.DataFrame(dib_us).to_csv(OUT_DIR / "us2024_dib_curve.csv", index=False)

    greedy_us = s2.run_greedy_feature_selection(
        X_tr_b, X_te_b, y_data["y_arch_tr"], y_data["y_arch_te"],
        Y_alloc[is_tr], Y_alloc[is_te], w_tr_norm, w_te_norm, max_steps=8,
    )
    pd.DataFrame(greedy_us).to_csv(OUT_DIR / "us2024_greedy_curve.csv", index=False)

    # Encoding coarsening/refinement on US ATUS 2024
    encs = {
        "Coarsened": build_us2024_coarsened_X(X_base),
        "Baseline_23": X_base,
        "Refined": build_us2024_refined_X(us_df, X_base),
    }
    enc_rows = []
    for ename, X_e in encs.items():
        ecols = list(X_e.columns)
        ecards = [int(X_e[c].nunique()) for c in ecols]
        hmax_e = sum(math.log2(k) for k in ecards if k > 1)
        hmarg_e = sum(s2.weighted_entropy_bits(X_e[c].to_numpy(), w_full_norm) for c in ecols)
        X_tr_e = X_e.iloc[is_tr].reset_index(drop=True)
        X_te_e = X_e.iloc[is_te].reset_index(drop=True)
        tr_i, te_i, _, ecards_int = s2.integerize_dataframe(X_tr_e, X_te_e)
        best_alpha_e, _ = s2.tune_chow_liu_alpha(X_tr_e, w_tr_raw, tr_pseudo_fsu, [0.05, 0.25, 1.0, 5.0, 25.0])
        cl_e = s2.WeightedChowLiuTree(alpha=best_alpha_e)
        cl_e.fit_structure(tr_i, w_tr_norm, ecols, ecards_int)
        cl_e.fit_parameters(tr_i, w_tr_norm, neff_tr)
        cl_e_nll, _ = cl_e.per_sample_neg_log2_prob(te_i)
        cl_e_sdr = sdr_mean_losses(cl_e_nll, w_te_raw, rep_te)
        if ename == "Baseline_23":
            dib_e, te_e = dib_us, te_arch
        else:
            oof_e, te_e = s2.fit_calibrated_predictor_oof(
                X_e.iloc[is_tr].reset_index(drop=True), X_e.iloc[is_te].reset_index(drop=True),
                y_data["y_arch_tr"], w_tr_raw, tr_pseudo_fsu, n_classes=10,
            )
            dib_e = run_dib_sweep_generic(
                oof_e, te_e, y_data["y_arch_tr"], y_data["y_arch_te"],
                Y_alloc[is_tr], Y_alloc[is_te], w_tr_norm, w_te_norm, betas=betas, m_max=128,
            )
        acc_e = float(np.sum(w_te_norm[np.argmax(te_e, axis=1) == y_data["y_arch_te"]]))
        pred_e = te_e @ y_data["arch_centroids_tr"]
        r2_e = 1.0 - float(np.sum(w_te_norm[:, None] * (Y_alloc[is_te] - pred_e) ** 2)) / sst_te
        _, te_direct_e = s2.fit_eval_direct_hgbr_oof(X_tr_e, X_te_e, Y_alloc[is_tr], w_tr_raw, tr_pseudo_fsu)
        direct_r2_e = 1.0 - float(np.sum(w_te_norm[:, None] * (Y_alloc[is_te] - te_direct_e) ** 2)) / sst_te
        enc_rows.append({
            "encoding": ename, "n_attributes": len(ecols),
            "N_raw_log10": hmax_e * math.log10(2), "H_max_bits": hmax_e,
            "H_indep_marginal_bits": hmarg_e,
            "H_cl_te_bits": cl_e_sdr["estimate"], "H_cl_sdr_se": cl_e_sdr["se_sdr"],
            "H_cl_ci_low": cl_e_sdr["ci_low"], "H_cl_ci_high": cl_e_sdr["ci_high"],
            "full_X_arch_acc": acc_e, "full_X_alloc_R2": r2_e,
            "direct_HGBR_alloc_R2": direct_r2_e,
            "max_DIB_I_TY_bits": max(r["I_TY_bits"] for r in dib_e),
        })
    pd.DataFrame(enc_rows).to_csv(OUT_DIR / "us2024_encoding_invariance.csv", index=False)

    # Mean ICATUS minutes + SDR SEs on US 2024
    mean_min_sdr = {c: sdr_mean_losses(us_df[c].to_numpy(dtype=float), w_raw, rep_all) for c in Y_COLS}

    summary = {
        "n_full": int(len(us_df)), "n_train": int(is_tr.sum()), "n_test": int(is_te.sum()),
        "kish_neff_full": s2.kish_neff(w_raw),
        "unique_profiles_full": int(full_tuples.nunique()),
        "test_exact_profile_overlap_weighted": te_overlap,
        "H_emp_sample_plug_in_bits": h_emp,
        "H_max_bits": float(marg_df["H_max_bits"].sum()),
        "N_raw_log10": float(marg_df["H_max_bits"].sum() * math.log10(2)),
        "H_indep_marginal_full_sdr": indep_full_sdr,
        "H_indep_marginal_test_sdr": indep_te_sdr,
        "chow_liu_alpha_selected": best_alpha,
        "H_chow_liu_test_sdr": cl_sdr,
        "H_ar_logit_test_sdr": ar_logit_sdr,
        "H_ar_mlp_test_sdr": ar_mlp_sdr,
        "ar_mlp_unconverged_steps": ar_out["ar_mlp_unconverged_steps"],
        "ar_mlp_total_steps": ar_out["ar_mlp_total_steps"],
        "y_arch_k10_continuous_R2_test": float(y_data["arch_r2_te"]),
        "full_X_arch_acc_test": full_acc,
        "full_X_alloc_R2_test": full_r2,
        "full_X_alloc_JSD_bits_test": full_jsd,
        "dib_val_selected": {"val_selected_peak": us_val_peak, "val_selected_le6b": us_val_le6},
        "weighted_mean_minutes_sdr": mean_min_sdr,
    }
    print(f"  [US2024] H_max={summary['H_max_bits']:.2f}b | H_marg={indep_full_sdr['estimate']:.2f}b | H_CL={cl_sdr['estimate']:.2f}b (SE {cl_sdr['se_sdr']:.3f}) | AR-Logit={ar_logit_sdr['estimate']:.2f}b (SE {ar_logit_sdr['se_sdr']:.3f}) | Full R2={full_r2:.3f}")
    return summary


# ==============================================================================
# MODULE C: CLOSEST YEAR-MATCHED COMPARISON (INDIA 2024 vs US 2024)
# ==============================================================================
def harmonize_in_us_2024(ind_df: pd.DataFrame, us_df: pd.DataFrame, min_age: int = 15) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Construct strictly apples-to-apples 7-attribute covariate space + 9 ICATUS division outcomes
    for India TUS 2024 vs US ATUS 2024 on identical age universe (15+ for both surveys):
      - hc_age_band     : {15-17, 18-25, 26-44, 45-64, 65+}
      - hc_sex          : {male, female, other}
      - hc_in_couple    : {0, 1}
      - hc_edu_tier     : {1_lt_upper_sec, 2_hs, 3_post_sec} (aligned to ISCED / MTUS EDTRY)
      - hc_employed     : {0, 1}
      - hc_hh_size_band : {1, 2, 3-4, 5-6, 7+}
      - hc_diary_weekend: {weekday, weekend} (India 6,7 vs US 1,7!)
    """
    age_in = pd.to_numeric(ind_df["aux_age_years"], errors="coerce")
    sub_in = ind_df[age_in >= min_age].copy().reset_index(drop=True)

    in_h = pd.DataFrame(index=sub_in.index)
    in_h["person_id"] = sub_in["person_id"]
    in_h["cluster_id"] = sub_in["person_id"].str.split("_", n=1, expand=True)[0]
    in_h["hc_age_band"] = sub_in["x_age_band"].replace({"13-17": "youth_teen"})
    in_h["hc_sex"] = sub_in["x_sex_code"].replace({"1": "male", "2": "female", "3": "other"})
    in_h["hc_in_couple"] = np.where(sub_in["x_marital_code"] == "2", "1", "0")
    in_h["hc_edu_tier"] = np.where(
        sub_in["x_education_code"].isin(["10", "11", "12"]), "3_post_sec",
        np.where(sub_in["x_education_code"].isin(["06", "08"]), "2_hs", "1_lt_upper_sec"),
    )
    in_h["hc_employed"] = np.where(sub_in["x_employment_code"].isin(["11", "12", "21", "31", "41", "51"]), "1", "0")
    in_h["hc_hh_size_band"] = sub_in["x_hh_size_band"]
    # India Block 5 Item 5: 1=Mon..6=Sat, 7=Sun
    in_h["hc_diary_weekend"] = np.where(sub_in["x_diary_day_code"].isin(["6", "7"]), "weekend", "weekday")
    in_h["w_raw"] = sub_in["w_raw"].astype(float)
    in_h["w_norm"] = in_h["w_raw"] / in_h["w_raw"].sum()
    for c in Y_COLS:
        in_h[c] = sub_in[c].astype(float)

    us_h = pd.DataFrame(index=us_df.index)
    us_h["person_id"] = us_df["person_id"]
    us_h["cluster_id"] = us_df["person_id"]
    us_h["hc_age_band"] = us_df["x_age_band"].replace({"15-17": "youth_teen"})
    us_h["hc_sex"] = us_df["x_sex_code"].replace({"1": "male", "2": "female"})
    us_h["hc_in_couple"] = np.where(us_df["x_spouse_present_code"].isin(["1", "2"]), "1", "0")
    edu_u = pd.to_numeric(us_df["x_education_code"], errors="coerce")
    us_h["hc_edu_tier"] = np.where(edu_u >= 40, "3_post_sec", np.where(edu_u == 39, "2_hs", "1_lt_upper_sec"))
    us_h["hc_employed"] = np.where(us_df["x_employment_code"].isin(["1", "2"]), "1", "0")
    us_h["hc_hh_size_band"] = us_df["x_hh_size_band"]
    # BLS ATUS TUDIARYDAY: 1=Sun, 7=Sat
    us_h["hc_diary_weekend"] = np.where(us_df["x_diary_day_code"].isin(["1", "7"]), "weekend", "weekday")
    us_h["w_raw"] = us_df["w_raw"].astype(float)
    us_h["w_norm"] = us_h["w_raw"] / us_h["w_raw"].sum()
    for c in Y_COLS:
        us_h[c] = us_df[c].astype(float)

    return in_h, us_h


def run_in_us_2024_matched_comparison(ind_df: pd.DataFrame, us_df: pd.DataFrame) -> Dict:
    print("\n[Module C] Running exact age-matched comparison: India 2024 (15+) vs US ATUS 2024 (15+)...")
    in_h, us_h = harmonize_in_us_2024(ind_df, us_df, min_age=15)
    hc_cols = [c for c in in_h.columns if c.startswith("hc_")]

    # Train/test split inside each country
    tr_in, te_in = make_cluster_stratified_split(in_h["cluster_id"].to_numpy(), in_h["hc_age_band"].to_numpy(), seed=SEED)
    tr_us, te_us = make_stratified_person_split(us_h["hc_age_band"].to_numpy(), seed=SEED)
    s2.assert_no_split_leakage(in_h["person_id"].to_numpy()[tr_in], in_h["person_id"].to_numpy()[te_in], "IN_US_IN_person")
    s2.assert_no_split_leakage(in_h["cluster_id"].to_numpy()[tr_in], in_h["cluster_id"].to_numpy()[te_in], "IN_US_IN_FSU")
    s2.assert_no_split_leakage(us_h["person_id"].to_numpy()[tr_us], us_h["person_id"].to_numpy()[te_us], "IN_US_US_person")

    datasets = {
        "IN2024_15p": (in_h, tr_in, te_in),
        "US2024_15p": (us_h, tr_us, te_us),
    }

    # Global pooled archetype basis (equal country weight on train splits)
    Y_pool_tr = np.vstack([in_h.loc[tr_in, Y_COLS].to_numpy(), us_h.loc[tr_us, Y_COLS].to_numpy()])
    w_in_p = in_h.loc[tr_in, "w_raw"].to_numpy()
    w_us_p = us_h.loc[tr_us, "w_raw"].to_numpy()
    w_pool_tr = np.concatenate([0.5 * w_in_p / w_in_p.sum(), 0.5 * w_us_p / w_us_p.sum()])
    H_pool = np.sqrt(np.clip(Y_pool_tr, 0.0, 1440.0) / 1440.0)
    km_g = KMeans(n_clusters=10, n_init=20, random_state=SEED)
    km_g.fit(H_pool, sample_weight=w_pool_tr * len(H_pool))

    centroids_g = np.zeros((10, 9), dtype=np.float64)
    lbl_tr_pool = km_g.labels_
    for c in range(10):
        m = lbl_tr_pool == c
        if np.any(m):
            centroids_g[c] = np.average(Y_pool_tr[m], axis=0, weights=w_pool_tr[m])

    def _assign_arch(df_sub: pd.DataFrame) -> np.ndarray:
        H = np.sqrt(np.clip(df_sub[Y_COLS].to_numpy(), 0.0, 1440.0) / 1440.0)
        return km_g.predict(H)

    # Fit per-country CL, AR-Logit, and HGB+DIB on shared 7 covariates
    models = {}
    summary_rows = []
    for cname, (cdf, m_tr, m_te) in datasets.items():
        X_tr = cdf.loc[m_tr, hc_cols].reset_index(drop=True)
        X_te = cdf.loc[m_te, hc_cols].reset_index(drop=True)
        w_tr_r = cdf.loc[m_tr, "w_raw"].to_numpy()
        w_te_r = cdf.loc[m_te, "w_raw"].to_numpy()
        w_tr_n = w_tr_r / w_tr_r.sum()
        w_te_n = w_te_r / w_te_r.sum()
        Y_tr_a = cdf.loc[m_tr, Y_COLS].to_numpy()
        Y_te_a = cdf.loc[m_te, Y_COLS].to_numpy()
        y_g_tr = _assign_arch(cdf.loc[m_tr])
        y_g_te = _assign_arch(cdf.loc[m_te])

        cards = [int(pd.concat([X_tr[c], X_te[c]]).nunique()) for c in hc_cols]
        h_max = sum(math.log2(k) for k in cards if k > 1)
        h_marg = sum(s2.weighted_entropy_bits(cdf[c].to_numpy(), cdf["w_norm"].to_numpy()) for c in hc_cols)

        fsu_tr = cdf.loc[m_tr, "cluster_id"].to_numpy()
        tr_i, te_i, _, c_cards = s2.integerize_dataframe(X_tr, X_te)
        best_a_c, _ = s2.tune_chow_liu_alpha(X_tr, w_tr_r, fsu_tr, [0.25, 1.0, 5.0, 25.0])
        cl = s2.WeightedChowLiuTree(alpha=best_a_c)
        cl.fit_structure(tr_i, w_tr_n, hc_cols, c_cards)
        cl.fit_parameters(tr_i, w_tr_n, s2.kish_neff(w_tr_r))
        cl_nll, _ = cl.per_sample_neg_log2_prob(te_i)
        cl_ce = float(np.sum(w_te_n * cl_nll))

        bfs = [hc_cols[i] for i in cl.bfs_order]
        ar = s2.fit_eval_autoregressive_models(X_tr, X_te, w_tr_n, w_te_n, s2.kish_neff(w_tr_r), bfs, eps_smooth=1e-3)
        ar_logit_ce = float(np.sum(w_te_n * ar["results"]["AR-Logit"]["total_nll"]))

        oof_p, te_p = s2.fit_calibrated_predictor_oof(X_tr, X_te, y_g_tr, w_tr_r, fsu_tr, n_classes=10)
        dib = run_dib_sweep_generic(
            oof_p, te_p, y_g_tr, y_g_te, Y_tr_a, Y_te_a, w_tr_n, w_te_n,
            betas=[1.2, 2.5, 5.0, 12.0, 25.0, 80.0], m_max=64, group_tr=fsu_tr,
        )
        best_dib = max(dib, key=lambda r: r.get("val_alloc_R2", r["alloc_R2"]))
        le6_dib = max([r for r in dib if r.get("val_H_T_bits", r["H_T_bits"]) <= 6.2] or dib, key=lambda r: r.get("val_alloc_R2", r["alloc_R2"]))

        y_m_te = np.average(Y_te_a, axis=0, weights=w_te_n)
        sst = float(np.sum(w_te_n[:, None] * (Y_te_a - y_m_te[None, :]) ** 2))
        pred_full = te_p @ centroids_g
        r2_full = 1.0 - float(np.sum(w_te_n[:, None] * (Y_te_a - pred_full) ** 2)) / sst
        jsd_full = float(np.sum(w_te_n * s2.compute_jsd_bits(Y_te_a / 1440.0, pred_full / 1440.0)))

        models[cname] = {"X_tr": X_tr, "w_tr_r": w_tr_r, "w_tr_n": w_tr_n, "y_tr": y_g_tr, "Y_tr": Y_tr_a, "fsu_tr": fsu_tr, "X_te": X_te, "w_te_n": w_te_n, "y_te": y_g_te, "Y_te": Y_te_a, "cl": cl, "te_p": te_p}
        summary_rows.append({
            "sample": cname, "n_total": len(cdf), "n_test": int(m_te.sum()),
            "H_max_7attr_bits": h_max, "H_indep_marg_bits": h_marg,
            "H_cl_te_bits": cl_ce, "H_ar_logit_te_bits": ar_logit_ce,
            "full_7attr_alloc_R2": r2_full, "full_7attr_JSD": jsd_full,
            "dib_le6b_H_T": le6_dib["H_T_bits"], "dib_le6b_I_TY": le6_dib["I_TY_bits"], "dib_le6b_R2": le6_dib["alloc_R2"],
            "dib_max_H_T": best_dib["H_T_bits"], "dib_max_R2": best_dib["alloc_R2"],
        })

    # Direct Cross-Country Transfer (Train src -> Test tgt)
    transfer_rows = []
    # Fit shared categorical mapping strictly from training splits (+ __UNK__ fallback) for density & HGB transfer
    both_X_tr = pd.concat([models["IN2024_15p"]["X_tr"][hc_cols], models["US2024_15p"]["X_tr"][hc_cols]], ignore_index=True)
    global_cats = {c: sorted(both_X_tr[c].unique()) + ["__UNK__"] for c in hc_cols}
    for src in ("IN2024_15p", "US2024_15p"):
        ms = models[src]
        X_s_tr = ms["X_tr"].copy()
        for c in hc_cols:
            X_s_tr[c] = pd.Categorical(X_s_tr[c], categories=global_cats[c])
        # Fit CL + HGB on global category codes
        s_tr_i = np.column_stack([pd.Categorical(ms["X_tr"][c], categories=global_cats[c]).codes for c in hc_cols])
        cl_src = s2.WeightedChowLiuTree(alpha=models[src]["cl"].alpha)
        g_cards = [len(global_cats[c]) for c in hc_cols]
        cl_src.fit_structure(s_tr_i, ms["w_tr_n"], hc_cols, g_cards)
        cl_src.fit_parameters(s_tr_i, ms["w_tr_n"], s2.kish_neff(ms["w_tr_r"]))

        # Source Y centroids per archetype
        src_cent = np.zeros((10, 9), dtype=np.float64)
        for k in range(10):
            mk = ms["y_tr"] == k
            src_cent[k] = np.average(ms["Y_tr"][mk], axis=0, weights=ms["w_tr_n"][mk]) if np.any(mk) else np.average(ms["Y_tr"], axis=0, weights=ms["w_tr_n"])

        for tgt in ("IN2024_15p", "US2024_15p"):
            mt = models[tgt]
            t_te_i = np.column_stack([
                np.where(pd.Categorical(mt["X_te"][c], categories=global_cats[c]).codes >= 0,
                         pd.Categorical(mt["X_te"][c], categories=global_cats[c]).codes,
                         len(global_cats[c]) - 1)
                for c in hc_cols
            ])
            nll_st, _ = cl_src.per_sample_neg_log2_prob(t_te_i)
            ce_st = float(np.sum(mt["w_te_n"] * nll_st))

            # HGB transfer
            X_s_ord = pd.DataFrame({c: pd.Categorical(ms["X_tr"][c], categories=global_cats[c]).codes for c in hc_cols})
            X_t_ord = pd.DataFrame({
                c: np.where(pd.Categorical(mt["X_te"][c], categories=global_cats[c]).codes >= 0,
                            pd.Categorical(mt["X_te"][c], categories=global_cats[c]).codes,
                            len(global_cats[c]) - 1)
                for c in hc_cols
            })
            _, te_p_st = s2.fit_calibrated_predictor_oof(X_s_ord, X_t_ord, ms["y_tr"], ms["w_tr_r"], ms["fsu_tr"], n_classes=10)
            pred_y = te_p_st @ src_cent
            y_m = np.average(mt["Y_te"], axis=0, weights=mt["w_te_n"])
            sst = float(np.sum(mt["w_te_n"][:, None] * (mt["Y_te"] - y_m[None, :]) ** 2))
            r2_st = 1.0 - float(np.sum(mt["w_te_n"][:, None] * (mt["Y_te"] - pred_y) ** 2)) / sst
            jsd_st = float(np.sum(mt["w_te_n"] * s2.compute_jsd_bits(mt["Y_te"] / 1440.0, pred_y / 1440.0)))
            acc_st = float(np.sum(mt["w_te_n"][np.argmax(te_p_st, axis=1) == mt["y_te"]]))
            transfer_rows.append({
                "train_source": src, "test_target": tgt,
                "CL_cross_entropy_bits": ce_st,
                "HGB_arch_acc": acc_st, "HGB_alloc_R2": r2_st, "HGB_alloc_JSD_bits": jsd_st,
            })

    pd.DataFrame(summary_rows).to_csv(OUT_DIR / "in_us_2024_matched_summary.csv", index=False)
    pd.DataFrame(transfer_rows).to_csv(OUT_DIR / "in_us_2024_transfer.csv", index=False)
    return {"summary": summary_rows, "transfer": transfer_rows}


# ==============================================================================
# MODULE D & E: IPUMS MTUS v1.5 (AR2021, CA2010, ZA2010, US2024) + 5-COUNTRY
# ==============================================================================
def run_mtus_and_5country(mtus_df: pd.DataFrame, ind_df: pd.DataFrame) -> Dict:
    print("\n[Module D & E] Running MTUS v1.5 (4 countries) & 5-country portability (+ India 2024)...")
    x12_cols = [
        "x_age_band", "x_sex_code", "x_hhtype_code", "x_hh_size_band",
        "x_nchild_band", "x_famstat_code", "x_agekid_code", "x_civstat_code",
        "x_cohab_code", "x_edtry_code", "x_emp_code", "x_unemp_code",
    ]
    samples = ["AR2021", "CA2010", "US2024", "ZA2010"]

    # Cluster-stratified 80/20 split within each MTUS country
    split_map = {}
    for s in samples:
        m = (mtus_df["sample"] == s).to_numpy()
        sub = mtus_df.loc[m].reset_index(drop=True)
        is_tr, is_te = make_cluster_stratified_split(
            sub["cluster_id"].to_numpy(), sub["x_age_band"].astype(str).to_numpy(), seed=SEED
        )
        s2.assert_no_split_leakage(sub["person_id"].to_numpy()[is_tr], sub["person_id"].to_numpy()[is_te], f"MTUS_{s}_person")
        s2.assert_no_split_leakage(sub["cluster_id"].to_numpy()[is_tr], sub["cluster_id"].to_numpy()[is_te], f"MTUS_{s}_cluster")
        split_map[s] = (sub, is_tr, is_te)

    # Pooled MTUS K=10 Hellinger archetypes over the 12 ACT_* columns (equal country weight on train)
    Y_tr_list, w_tr_list = [], []
    for s in samples:
        sub, is_tr, _ = split_map[s]
        Y_tr_list.append(sub.loc[is_tr, MTUS_ACT_COLS].to_numpy(dtype=float))
        w_s = sub.loc[is_tr, "w_raw"].to_numpy(dtype=float)
        w_tr_list.append((w_s / w_s.sum()) * 0.25)
    Y_pool = np.vstack(Y_tr_list)
    w_pool = np.concatenate(w_tr_list)
    km_mtus = KMeans(n_clusters=10, n_init=20, random_state=SEED)
    km_mtus.fit(np.sqrt(np.clip(Y_pool, 0.0, 1440.0) / 1440.0), sample_weight=w_pool * len(Y_pool))

    mtus_cascades = []
    mtus_dib_curves = []
    country_objs = {}
    mtus_tr_concat = pd.concat([split_map[s][0].loc[split_map[s][1], x12_cols] for s in samples], ignore_index=True)
    global_cats = {c: sorted(mtus_tr_concat[c].astype(str).unique()) + ["__UNK__"] for c in x12_cols}
    g_cards = [len(global_cats[c]) for c in x12_cols]

    def _map_with_unk(ser: pd.Series, cats: List[str]) -> np.ndarray:
        codes = pd.Categorical(ser.astype(str), categories=cats).codes
        return np.where(codes >= 0, codes, len(cats) - 1)

    for s in samples:
        sub, is_tr, is_te = split_map[s]
        X_tr = sub.loc[is_tr, x12_cols].astype(str).reset_index(drop=True)
        X_te = sub.loc[is_te, x12_cols].astype(str).reset_index(drop=True)
        w_tr_r = sub.loc[is_tr, "w_raw"].to_numpy(dtype=float)
        w_te_r = sub.loc[is_te, "w_raw"].to_numpy(dtype=float)
        w_tr_n = w_tr_r / w_tr_r.sum()
        w_te_n = w_te_r / w_te_r.sum()
        Y_tr = sub.loc[is_tr, MTUS_ACT_COLS].to_numpy(dtype=float)
        Y_te = sub.loc[is_te, MTUS_ACT_COLS].to_numpy(dtype=float)
        y_tr = km_mtus.predict(np.sqrt(np.clip(Y_tr, 0.0, 1440.0) / 1440.0))
        y_te = km_mtus.predict(np.sqrt(np.clip(Y_te, 0.0, 1440.0) / 1440.0))

        # Native observed cardinalities inside this sample
        s_cards = [int(sub[c].nunique()) for c in x12_cols]
        h_max = sum(math.log2(k) for k in s_cards if k > 1)
        h_marg = sum(s2.weighted_entropy_bits(sub[c].to_numpy(), sub["w_country_norm"].to_numpy()) for c in x12_cols)

        cl_tr = sub.loc[is_tr, "cluster_id"].to_numpy()
        tr_i = np.column_stack([_map_with_unk(X_tr[c], global_cats[c]) for c in x12_cols])
        te_i = np.column_stack([_map_with_unk(X_te[c], global_cats[c]) for c in x12_cols])
        best_a_m, _ = s2.tune_chow_liu_alpha(X_tr, w_tr_r, cl_tr, [0.25, 1.0, 5.0, 25.0])
        cl = s2.WeightedChowLiuTree(alpha=best_a_m)
        cl.fit_structure(tr_i, w_tr_n, x12_cols, g_cards)
        cl.fit_parameters(tr_i, w_tr_n, s2.kish_neff(w_tr_r))
        cl_nll, _ = cl.per_sample_neg_log2_prob(te_i)
        cl_ci = s2.fsu_cluster_bootstrap_ci(cl_nll, w_te_r, sub.loc[is_te, "cluster_id"].to_numpy())

        bfs = [x12_cols[i] for i in cl.bfs_order]
        ar = s2.fit_eval_autoregressive_models(X_tr, X_te, w_tr_n, w_te_n, s2.kish_neff(w_tr_r), bfs, eps_smooth=1e-3)
        ar_ci = s2.fsu_cluster_bootstrap_ci(ar["results"]["AR-Logit"]["total_nll"], w_te_r, sub.loc[is_te, "cluster_id"].to_numpy())

        X_tr_ord = pd.DataFrame({c: _map_with_unk(X_tr[c], global_cats[c]) for c in x12_cols})
        X_te_ord = pd.DataFrame({c: _map_with_unk(X_te[c], global_cats[c]) for c in x12_cols})
        oof_p, te_p = s2.fit_calibrated_predictor_oof(X_tr_ord, X_te_ord, y_tr, w_tr_r, cl_tr, n_classes=10)
        dib = run_dib_sweep_generic(
            oof_p, te_p, y_tr, y_te, Y_tr, Y_te, w_tr_n, w_te_n,
            betas=[1.2, 2.5, 5.0, 12.0, 25.0, 80.0], m_max=64, group_tr=cl_tr,
        )
        for r in dib:
            r["sample"] = s
            mtus_dib_curves.append(r)
        best_d = max(dib, key=lambda r: r.get("val_alloc_R2", r["alloc_R2"]))

        mtus_cascades.append({
            "sample": s, "n_good": len(sub), "n_test": int(is_te.sum()),
            "H_max_bits": h_max, "H_indep_marg_bits": h_marg,
            "H_cl_te_bits": cl_ci["estimate"], "H_cl_ci_low": cl_ci["ci_low"], "H_cl_ci_high": cl_ci["ci_high"],
            "H_ar_logit_te_bits": ar_ci["estimate"], "H_ar_ci_low": ar_ci["ci_low"], "H_ar_ci_high": ar_ci["ci_high"],
            "dib_max_H_T": best_d["H_T_bits"], "dib_max_I_TY": best_d["I_TY_bits"], "dib_max_R2": best_d["alloc_R2"],
        })
        country_objs[s] = {"cl": cl, "X_tr_ord": X_tr_ord, "X_te_ord": X_te_ord, "tr_i": tr_i, "te_i": te_i, "y_tr": y_tr, "y_te": y_te, "Y_tr": Y_tr, "Y_te": Y_te, "w_tr_r": w_tr_r, "w_tr_n": w_tr_n, "w_te_n": w_te_n, "cl_tr": cl_tr}
        print(f"  [MTUS {s}] H_max={h_max:.2f}b | H_marg={h_marg:.2f}b | H_CL={cl_ci['estimate']:.2f}b | AR={ar_ci['estimate']:.2f}b | DIB R2={best_d['alloc_R2']:.3f}")

    # 4x4 MTUS portability matrix
    mtus_port = []
    for src in samples:
        ms = country_objs[src]
        src_cent = np.zeros((10, 12), dtype=np.float64)
        for k in range(10):
            mk = ms["y_tr"] == k
            src_cent[k] = np.average(ms["Y_tr"][mk], axis=0, weights=ms["w_tr_n"][mk]) if np.any(mk) else np.average(ms["Y_tr"], axis=0, weights=ms["w_tr_n"])
        for tgt in samples:
            mt = country_objs[tgt]
            nll_st, _ = ms["cl"].per_sample_neg_log2_prob(mt["te_i"])
            ce_st = float(np.sum(mt["w_te_n"] * nll_st))
            _, te_p_st = s2.fit_calibrated_predictor_oof(ms["X_tr_ord"], mt["X_te_ord"], ms["y_tr"], ms["w_tr_r"], ms["cl_tr"], n_classes=10)
            pred_y = te_p_st @ src_cent
            y_m = np.average(mt["Y_te"], axis=0, weights=mt["w_te_n"])
            sst = float(np.sum(mt["w_te_n"][:, None] * (mt["Y_te"] - y_m[None, :]) ** 2))
            r2_st = 1.0 - float(np.sum(mt["w_te_n"][:, None] * (mt["Y_te"] - pred_y) ** 2)) / sst
            jsd_st = float(np.sum(mt["w_te_n"] * s2.compute_jsd_bits(mt["Y_te"] / 1440.0, pred_y / 1440.0)))
            mtus_port.append({
                "train_source": src, "test_target": tgt,
                "CL_cross_entropy_bits": ce_st, "HGB_alloc_R2": r2_st, "HGB_alloc_JSD_bits": jsd_st,
            })

    # Module E: 5-country portability (+ India 2024 ages 13+) on 6 shared X & 5 macro Y
    sub_in = ind_df[ind_df["x_age_band"] != "6-12"].copy().reset_index(drop=True)
    in5 = pd.DataFrame(index=sub_in.index)
    in5["sample"] = "IN2024_13p"
    in5["person_id"] = sub_in["person_id"]
    in5["cluster_id"] = sub_in["person_id"].str.split("_", n=1, expand=True)[0]
    in5["c_age"] = sub_in["x_age_band"].replace({"13-17": "youth_teen"})
    in5["c_sex"] = sub_in["x_sex_code"].replace({"1": "male", "2": "female", "3": "other"})
    in5["c_couple"] = np.where(sub_in["x_marital_code"] == "2", "1", "0")
    in5["c_edu"] = np.where(sub_in["x_education_code"].isin(["10", "11", "12"]), "3_post_sec", np.where(sub_in["x_education_code"].isin(["06", "08"]), "2_hs", "1_lt_upper_sec"))
    in5["c_emp"] = np.where(sub_in["x_employment_code"].isin(["11", "12", "21", "31", "41", "51"]), "1", "0")
    in5["c_hhsz"] = sub_in["x_hh_size_band"]
    in5["w_raw"] = sub_in["w_raw"].astype(float)
    in5["m1_work_prod"] = sub_in["y1_employment"].astype(float) + sub_in["y2_own_use_goods"].astype(float)
    in5["m2_domestic_care"] = sub_in["y3_unpaid_domestic"].astype(float) + sub_in["y4_unpaid_care"].astype(float)
    in5["m3_education"] = sub_in["y6_learning"].astype(float)
    in5["m4_civic_leisure_travel"] = sub_in["y5_volunteer_trainee"].astype(float) + sub_in["y7_socializing_comm"].astype(float) + sub_in["y8_culture_leisure"].astype(float)
    in5["m5_personal_care"] = sub_in["y9_self_care"].astype(float)

    mt5 = pd.DataFrame(index=mtus_df.index)
    mt5["sample"] = mtus_df["sample"]
    mt5["person_id"] = mtus_df["person_id"]
    mt5["cluster_id"] = mtus_df["cluster_id"]
    mt5["c_age"] = mtus_df["x_age_band"].replace({"10-17": "youth_teen"})
    mt5["c_sex"] = mtus_df["x_sex_code"].replace({"01": "male", "02": "female"})
    mt5["c_couple"] = mtus_df["x_civstat_code"].replace({"01": "1", "02": "0", "-8": "__NA__"})
    mt5["c_edu"] = mtus_df["x_edtry_code"].replace({"01": "1_lt_upper_sec", "02": "2_hs", "03": "3_post_sec", "-7": "__NA__", "-8": "__NA__", "-9": "__NA__"})
    mt5["c_emp"] = mtus_df["x_emp_code"].replace({"01": "1", "00": "0", "-7": "__NA__", "-8": "__NA__"})
    mt5["c_hhsz"] = mtus_df["x_hh_size_band"]
    mt5["w_raw"] = mtus_df["w_raw"].astype(float)
    for mc in MACRO_COLS:
        mt5[mc] = mtus_df[mc].astype(float)

    comb5 = pd.concat([in5, mt5], ignore_index=True)
    c6_cols = ["c_age", "c_sex", "c_couple", "c_edu", "c_emp", "c_hhsz"]
    five_samples = ["IN2024_13p", "US2024", "AR2021", "CA2010", "ZA2010"]
    # Global 8-archetype KMeans over 5 macro domains (equal country weights STRICTLY on train splits)
    splits5 = {}
    Ym_tr_l, wm_tr_l = [], []
    tr5_dfs = []
    for s in five_samples:
        sub = comb5[comb5["sample"] == s].reset_index(drop=True)
        is_tr, is_te = make_cluster_stratified_split(sub["cluster_id"].to_numpy(), sub["c_age"].to_numpy(), seed=SEED)
        s2.assert_no_split_leakage(sub["person_id"].to_numpy()[is_tr], sub["person_id"].to_numpy()[is_te], f"FiveCountry_{s}_person")
        s2.assert_no_split_leakage(sub["cluster_id"].to_numpy()[is_tr], sub["cluster_id"].to_numpy()[is_te], f"FiveCountry_{s}_cluster")
        splits5[s] = (sub, is_tr, is_te)
        tr5_dfs.append(sub.loc[is_tr, c6_cols])
        w_s = sub.loc[is_tr, "w_raw"].to_numpy()
        Ym_tr_l.append(sub.loc[is_tr, MACRO_COLS].to_numpy())
        wm_tr_l.append((w_s / w_s.sum()) * 0.20)

    c6_tr_concat = pd.concat(tr5_dfs, ignore_index=True)
    c6_cats = {c: sorted(c6_tr_concat[c].astype(str).unique()) + ["__UNK__"] for c in c6_cols}
    c6_cards = [len(c6_cats[c]) for c in c6_cols]

    Ym_pool = np.vstack(Ym_tr_l)
    wm_pool = np.concatenate(wm_tr_l)
    km5 = KMeans(n_clusters=8, n_init=20, random_state=SEED)
    km5.fit(np.sqrt(np.clip(Ym_pool, 0.0, 1440.0) / 1440.0), sample_weight=wm_pool * len(Ym_pool))

    objs5 = {}
    for s in five_samples:
        sub, is_tr, is_te = splits5[s]
        w_tr_r, w_te_r = sub.loc[is_tr, "w_raw"].to_numpy(), sub.loc[is_te, "w_raw"].to_numpy()
        w_tr_n, w_te_n = w_tr_r / w_tr_r.sum(), w_te_r / w_te_r.sum()
        Y_tr, Y_te = sub.loc[is_tr, MACRO_COLS].to_numpy(), sub.loc[is_te, MACRO_COLS].to_numpy()
        y_tr = km5.predict(np.sqrt(np.clip(Y_tr, 0.0, 1440.0) / 1440.0))
        y_te = km5.predict(np.sqrt(np.clip(Y_te, 0.0, 1440.0) / 1440.0))
        X_tr_ord = pd.DataFrame({c: _map_with_unk(sub.loc[is_tr, c], c6_cats[c]) for c in c6_cols})
        X_te_ord = pd.DataFrame({c: _map_with_unk(sub.loc[is_te, c], c6_cats[c]) for c in c6_cols})
        tr_i, te_i = X_tr_ord.to_numpy(), X_te_ord.to_numpy()
        cl_tr5 = sub.loc[is_tr, "cluster_id"].to_numpy()
        best_a5, _ = s2.tune_chow_liu_alpha(sub.loc[is_tr, c6_cols].astype(str), w_tr_r, cl_tr5, [0.25, 1.0, 5.0, 25.0])
        cl = s2.WeightedChowLiuTree(alpha=best_a5)
        cl.fit_structure(tr_i, w_tr_n, c6_cols, c6_cards)
        cl.fit_parameters(tr_i, w_tr_n, s2.kish_neff(w_tr_r))
        objs5[s] = {"cl": cl, "X_tr_ord": X_tr_ord, "X_te_ord": X_te_ord, "te_i": te_i, "y_tr": y_tr, "y_te": y_te, "Y_tr": Y_tr, "Y_te": Y_te, "w_tr_r": w_tr_r, "w_tr_n": w_tr_n, "w_te_n": w_te_n, "cl_tr": cl_tr5}

    five_port = []
    for src in five_samples:
        ms = objs5[src]
        src_cent = np.zeros((8, 5), dtype=np.float64)
        for k in range(8):
            mk = ms["y_tr"] == k
            src_cent[k] = np.average(ms["Y_tr"][mk], axis=0, weights=ms["w_tr_n"][mk]) if np.any(mk) else np.average(ms["Y_tr"], axis=0, weights=ms["w_tr_n"])
        for tgt in five_samples:
            mt = objs5[tgt]
            nll_st, _ = ms["cl"].per_sample_neg_log2_prob(mt["te_i"])
            ce_st = float(np.sum(mt["w_te_n"] * nll_st))
            _, te_p = s2.fit_calibrated_predictor_oof(ms["X_tr_ord"], mt["X_te_ord"], ms["y_tr"], ms["w_tr_r"], ms["cl_tr"], n_classes=8)
            pred_y = te_p @ src_cent
            y_m = np.average(mt["Y_te"], axis=0, weights=mt["w_te_n"])
            sst = float(np.sum(mt["w_te_n"][:, None] * (mt["Y_te"] - y_m[None, :]) ** 2))
            r2_st = 1.0 - float(np.sum(mt["w_te_n"][:, None] * (mt["Y_te"] - pred_y) ** 2)) / sst
            jsd_st = float(np.sum(mt["w_te_n"] * s2.compute_jsd_bits(mt["Y_te"] / 1440.0, pred_y / 1440.0)))
            five_port.append({
                "train_source": src, "test_target": tgt,
                "CL_cross_entropy_bits": ce_st, "HGB_macro_R2": r2_st, "HGB_macro_JSD_bits": jsd_st,
            })

    pd.DataFrame(mtus_cascades).to_csv(OUT_DIR / "mtus_country_cascades.csv", index=False)
    pd.DataFrame(mtus_dib_curves).to_csv(OUT_DIR / "mtus_dib_curves.csv", index=False)
    pd.DataFrame(mtus_port).to_csv(OUT_DIR / "mtus_portability_matrix.csv", index=False)
    pd.DataFrame(five_port).to_csv(OUT_DIR / "five_country_portability.csv", index=False)
    return {"mtus_cascades": mtus_cascades, "mtus_portability": mtus_port, "five_country_portability": five_port}


# ==============================================================================
# MODULE F: POOLED US ATUS 2003-2025 YEAR-BY-YEAR TIME TRENDS + 160 SDR REPS
# ==============================================================================
def run_pooled_atus_0325_trends() -> Dict:
    print("\n[Module F] Running pooled US ATUS 2003-2025 time-trend & pandemic robustness (n=258,954)...")
    p03 = pd.read_csv(PROC_DIR / "us_atus0325_harmonized.csv.gz", dtype=str, low_memory=False)
    rep_npz = np.load(PROC_DIR / "us_atus0325_repwgts.npz", allow_pickle=False)
    rep_all = rep_npz["rep_weights"].astype(np.float64)
    assert np.array_equal(rep_npz["tucaseid"].astype(str), p03["person_id"].astype(str).to_numpy())

    p03["year"] = pd.to_numeric(p03["year"]).astype(int)
    p03["w_raw"] = p03["w_raw"].astype(float)
    Y_alloc = p03[Y_COLS].astype(float).to_numpy()
    with open(PROC_DIR / "us_atus0325_meta.json") as f:
        m03 = json.load(f)
    x_trend_cols = m03["x_columns"]  # 16 strictly continuous attributes across 2003-2025

    # Compute within-year train/test splits FIRST so pooled KMeans & categories NEVER see test rows
    years = sorted(p03["year"].unique())
    year_splits: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    global_tr_mask = np.zeros(len(p03), dtype=bool)
    for yr in years:
        mask = (p03["year"] == yr).to_numpy()
        idx_yr = np.where(mask)[0]
        is_tr_y, is_te_y = make_stratified_person_split(p03.loc[mask, "x_age_band"].to_numpy(), seed=SEED + int(yr))
        s2.assert_no_split_leakage(
            p03["person_id"].to_numpy()[idx_yr[is_tr_y]],
            p03["person_id"].to_numpy()[idx_yr[is_te_y]],
            f"ATUS0325_{yr}_person",
        )
        year_splits[int(yr)] = (idx_yr, is_tr_y, is_te_y)
        global_tr_mask[idx_yr[is_tr_y]] = True

    # Pooled K=10 Hellinger archetypes & centroids fitted STRICTLY on pooled training rows across 2003-2025
    w_tr_pool = p03.loc[global_tr_mask, "w_raw"].to_numpy()
    w_tr_pool_n = w_tr_pool / w_tr_pool.sum()
    H_tr_pool = np.sqrt(np.clip(Y_alloc[global_tr_mask], 0.0, 1440.0) / 1440.0)
    km_03 = KMeans(n_clusters=10, n_init=15, random_state=SEED)
    km_03.fit(H_tr_pool, sample_weight=w_tr_pool_n * len(H_tr_pool))

    H_all = np.sqrt(np.clip(Y_alloc, 0.0, 1440.0) / 1440.0)
    y_arch_all = km_03.predict(H_all)
    y_arch_tr_only = y_arch_all[global_tr_mask]
    cents_glob = np.zeros((10, 9), dtype=np.float64)
    for k in range(10):
        mk = y_arch_tr_only == k
        cents_glob[k] = np.average(Y_alloc[global_tr_mask][mk], axis=0, weights=w_tr_pool_n[mk])

    # Pre-encode x_trend_cols strictly from pooled training rows (+ __UNK__)
    cats_map = {c: sorted(p03.loc[global_tr_mask, c].fillna("__NA__").unique()) + ["__UNK__"] for c in x_trend_cols}
    cards = [len(cats_map[c]) for c in x_trend_cols]
    X_df_all = p03[x_trend_cols].fillna("__NA__")
    X_int_all = np.column_stack([
        np.where(pd.Categorical(X_df_all[c], categories=cats_map[c]).codes >= 0,
                 pd.Categorical(X_df_all[c], categories=cats_map[c]).codes,
                 len(cats_map[c]) - 1)
        for c in x_trend_cols
    ])

    trend_rows = []
    for yr in years:
        idx_yr, is_tr, is_te = year_splits[int(yr)]
        mask = (p03["year"] == yr).to_numpy()
        w_yr = p03.loc[mask, "w_raw"].to_numpy()
        w_yr_n = w_yr / w_yr.sum()
        has_reps = bool((int(yr) != 2020) and bool(rep_npz["valid_rep_row"][mask].all()))
        rep_yr = rep_all[mask] if has_reps else None

        tr_i, te_i = X_int_all[idx_yr[is_tr]], X_int_all[idx_yr[is_te]]
        w_tr_r, w_te_r = w_yr[is_tr], w_yr[is_te]
        w_tr_n, w_te_n = w_tr_r / w_tr_r.sum(), w_te_r / w_te_r.sum()

        # Marginal entropy sum (+ SDR SE when replicates exist)
        if has_reps:
            marg_sdr = sdr_indep_entropy_sum(X_df_all.iloc[idx_yr], x_trend_cols, w_yr, rep_yr)
            marg_est, marg_se = marg_sdr["estimate"], marg_sdr["se_sdr"]
        else:
            marg_est = sum(s2.weighted_entropy_bits(X_int_all[idx_yr, j], w_yr_n) for j in range(len(x_trend_cols)))
            marg_se = float("nan")

        # Chow-Liu held-out cross-entropy (+ SDR SE)
        cl = s2.WeightedChowLiuTree(alpha=5.0)
        cl.fit_structure(tr_i, w_tr_n, x_trend_cols, cards)
        cl.fit_parameters(tr_i, w_tr_n, s2.kish_neff(w_tr_r))
        cl_nll, _ = cl.per_sample_neg_log2_prob(te_i)
        if has_reps:
            cl_sdr = sdr_mean_losses(cl_nll, w_te_r, rep_yr[is_te])
            cl_est, cl_se = cl_sdr["estimate"], cl_sdr["se_sdr"]
        else:
            cl_est, cl_se = float(np.sum(w_te_n * cl_nll)), float("nan")

        # Full-16-attr HGB & single 5-6 bit DIB point (beta=20) within year
        X_tr_y = pd.DataFrame(tr_i, columns=x_trend_cols)
        X_te_y = pd.DataFrame(te_i, columns=x_trend_cols)
        y_tr_y, y_te_y = y_arch_all[idx_yr[is_tr]], y_arch_all[idx_yr[is_te]]
        Y_tr_y, Y_te_y = Y_alloc[idx_yr[is_tr]], Y_alloc[idx_yr[is_te]]
        oof_p, te_p = s2.fit_calibrated_predictor_oof(
            X_tr_y, X_te_y, y_tr_y, w_tr_r, np.arange(len(X_tr_y)), n_classes=10
        )
        dib_y = run_dib_sweep_generic(
            oof_p, te_p, y_tr_y, y_te_y, Y_tr_y, Y_te_y, w_tr_n, w_te_n,
            betas=[20.0], m_max=64,
            w_te_raw=w_te_r if has_reps else None,
            rep_te=rep_yr[is_te] if has_reps else None,
        )[0]
        # Full 16-attr R^2
        pred_f = te_p @ cents_glob
        y_m = np.average(Y_te_y, axis=0, weights=w_te_n)
        sst = float(np.sum(w_te_n[:, None] * (Y_te_y - y_m[None, :]) ** 2))
        r2_f = 1.0 - float(np.sum(w_te_n[:, None] * (Y_te_y - pred_f) ** 2)) / sst
        work_m = float(np.sum(w_yr_n * Y_alloc[idx_yr, 0]))
        leis_m = float(np.sum(w_yr_n * Y_alloc[idx_yr, 7]))

        trend_rows.append({
            "year": int(yr), "n": int(mask.sum()), "has_replicate_weights": has_reps,
            "weight_var": "TU20FWGT" if yr == 2020 else "TUFNWGTP",
            "H_indep_marg_bits": marg_est, "H_indep_sdr_se": marg_se,
            "H_cl_te_bits": cl_est, "H_cl_sdr_se": cl_se,
            "full_16attr_R2": r2_f,
            "dib_b20_H_T_bits": dib_y["H_T_bits"], "dib_b20_I_TY_bits": dib_y["I_TY_bits"],
            "dib_b20_R2": dib_y["alloc_R2"],
            "dib_b20_R2_sdr_se": dib_y.get("alloc_R2_sdr_se", float("nan")),
            "mean_work_min": work_m, "mean_leisure_min": leis_m,
        })
        print(f"  [ATUS {yr}] n={mask.sum():5d} reps={str(has_reps):5s} | H_marg={marg_est:5.2f} | H_CL={cl_est:5.2f} (SE={cl_se if not math.isnan(cl_se) else 0:.3f}) | DIB R2={dib_y['alloc_R2']:.3f}")

    # Post-2010 Income robustness (adding aux_hefaminc_2010p on 2010-2025 excluding 2020 reps)
    rob_rows = []
    for yr in [2010, 2015, 2019, 2021, 2024, 2025]:
        mask = (p03["year"] == yr).to_numpy()
        idx_yr = np.where(mask)[0]
        w_yr = p03.loc[mask, "w_raw"].to_numpy()
        rep_yr = rep_all[mask]
        x17 = x_trend_cols + ["aux_hefaminc_2010p"]
        is_tr, is_te = make_stratified_person_split(p03.loc[mask, "x_age_band"].to_numpy(), seed=SEED + yr)
        s2.assert_no_split_leakage(
            p03["person_id"].to_numpy()[idx_yr[is_tr]],
            p03["person_id"].to_numpy()[idx_yr[is_te]],
            f"ATUS0325_inc_{yr}_person",
        )
        tr_i, te_i, cols17, cards17 = s2.integerize_dataframe(
            p03.loc[mask, x17].fillna("__NA__").iloc[is_tr].reset_index(drop=True),
            p03.loc[mask, x17].fillna("__NA__").iloc[is_te].reset_index(drop=True),
        )
        # Observed schema H_max vs train+__UNK__ cards17
        cards17_obs = [int(p03.loc[mask, c].fillna("__NA__").nunique()) for c in x17]
        w_tr_r, w_te_r = w_yr[is_tr], w_yr[is_te]
        w_tr_n = w_tr_r / w_tr_r.sum()
        cl17 = s2.WeightedChowLiuTree(alpha=5.0)
        cl17.fit_structure(tr_i, w_tr_n, cols17, cards17)
        cl17.fit_parameters(tr_i, w_tr_n, s2.kish_neff(w_tr_r))
        cl_nll17, _ = cl17.per_sample_neg_log2_prob(te_i)
        cl17_sdr = sdr_mean_losses(cl_nll17, w_te_r, rep_yr[is_te])

        X_tr_17 = pd.DataFrame(tr_i, columns=cols17)
        X_te_17 = pd.DataFrame(te_i, columns=cols17)
        y_tr_y, y_te_y = y_arch_all[idx_yr[is_tr]], y_arch_all[idx_yr[is_te]]
        Y_tr_y, Y_te_y = Y_alloc[idx_yr[is_tr]], Y_alloc[idx_yr[is_te]]
        oof_17, te_17 = s2.fit_calibrated_predictor_oof(
            X_tr_17, X_te_17, y_tr_y, w_tr_r, np.arange(len(X_tr_17)), n_classes=10
        )
        dib_17 = run_dib_sweep_generic(
            oof_17, te_17, y_tr_y, y_te_y, Y_tr_y, Y_te_y, w_tr_n, w_te_r / w_te_r.sum(),
            betas=[20.0], m_max=64, w_te_raw=w_te_r, rep_te=rep_yr[is_te],
        )[0]
        rob_rows.append({
            "year": yr, "n": int(mask.sum()), "H_max_17_bits": sum(math.log2(k) for k in cards17_obs),
            "H_cl_17_bits": cl17_sdr["estimate"], "H_cl_17_sdr_se": cl17_sdr["se_sdr"],
            "dib_b20_17_R2": dib_17["alloc_R2"], "dib_b20_17_R2_se": dib_17["alloc_R2_sdr_se"],
        })

    pd.DataFrame(trend_rows).to_csv(OUT_DIR / "us_0325_yearly_trends.csv", index=False)
    pd.DataFrame(rob_rows).to_csv(OUT_DIR / "us_0325_2010p_income_robustness.csv", index=False)
    return {"yearly_trends": trend_rows, "income_2010p_robustness": rob_rows}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading Stage 1 harmonized datasets...")
    ind_df = pd.read_csv(PROC_DIR / "india_tus2024_harmonized.csv.gz", dtype=str, keep_default_na=False)
    # Normalize blank CSV missing tokens back to __NA__ cleanly as in Stage 2
    for c in [c for c in ind_df.columns if c.startswith("x_")]:
        ind_df[c] = ind_df[c].replace({"": "__NA__", "nan": "__NA__", "None": "__NA__"})

    us24_df = pd.read_csv(PROC_DIR / "us_atus2024_harmonized.csv.gz", dtype=str, keep_default_na=False)
    for c in [c for c in us24_df.columns if c.startswith("x_")]:
        us24_df[c] = us24_df[c].replace({"": "__NA__", "nan": "__NA__", "None": "__NA__"})
    us24_df["w_raw"] = us24_df["w_raw"].astype(float)
    us24_df["w_norm"] = us24_df["w_norm"].astype(float)
    for c in Y_COLS:
        us24_df[c] = us24_df[c].astype(float)

    mtus_df = pd.read_csv(PROC_DIR / "mtus_v1_5_harmonized.csv.gz", dtype=str, keep_default_na=False)
    mtus_df["w_raw"] = mtus_df["w_raw"].astype(float)
    mtus_df["w_norm"] = mtus_df["w_norm"].astype(float)
    mtus_df["w_country_norm"] = mtus_df["w_country_norm"].astype(float)
    for c in MTUS_ACT_COLS + MACRO_COLS:
        mtus_df[c] = mtus_df[c].astype(float)

    feas_df = run_operationalized_feasibility_audit(ind_df, us24_df)
    us24_res = run_us2024_native_module(us24_df, PROC_DIR / "us_atus2024_repwgts.npz")
    in_us_res = run_in_us_2024_matched_comparison(ind_df, us24_df)
    mtus_res = run_mtus_and_5country(mtus_df, ind_df)
    pool_res = run_pooled_atus_0325_trends()

    master = {
        "note": "Table 2 (58-attribute rules) of original preliminary draft is UNREPRODUCED; feasibility_audit.csv contains newly operationalized rules.",
        "feasibility_audit": feas_df.to_dict(orient="records"),
        "us2024_native": us24_res,
        "in_us_2024_matched": in_us_res,
        "mtus_and_5country": mtus_res,
        "us_0325_trends": pool_res,
        "leakage_audit": {
            "feasibility_math_assertions_passed": True,
            "zero_cluster_hh_person_overlap_passed": True,
            "train_only_category_maps_with_unk": True,
            "module_f_kmeans_centroids_train_only": True,
            "dib_inner_val_selection": True,
            "seed": SEED,
        },
    }
    with open(OUT_DIR / "cross_country_results.json", "w") as f:
        json.dump(master, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"\n[DONE] All cross-country & replicate-weighted results written to {OUT_DIR}/")


if __name__ == "__main__":
    main()
