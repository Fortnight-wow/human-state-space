#!/usr/bin/env python3
"""
Phase 2 Stress Tests & Robustness Benchmarks (India TUS 2024 & US ATUS 2024).

Implements strictly leak-free evaluations with identical survey splits and official
design-based uncertainty (200 FSU-cluster bootstrap in India; 160-replicate Fay-modified
SDR in U.S. ATUS 2024):
  1. Head-to-head compression benchmark at K_code in {16, 32, 64, 128}:
       (a) DIB (Strouse-Schwab on OOF posteriors, inner-val beta selection)
       (b) Weighted K-Means on OOF archetype posteriors p_hat(y|x)
       (c) Weighted K-Means on OOF direct 9-division predictions Y_hat_direct(x)
       (d) Greedy raw-attribute subsets (exact <=K_code prefix & top-K_code cell merge)
     Plus direct multi-output continuous regression baseline (Direct-HGBR, no discrete
     archetypes) and paired differences vs DIB with 95% CIs.
  2. Archetype granularity sensitivity: K in {5, 10, 20, 40} on India 2024 and US 2024.
  3. India simultaneous-activity robustness: equal_split vs major_only across all 9
     ICATUS divisions (highlighting y4_unpaid_care) and full DIB/Direct-HGBR comparison.
"""

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

import stage2_analyze as s2
import stage2_cross_country as cc

PROC_DIR = Path("/Users/acads/Downloads/Research/data/processed")
OUT_DIR = Path("/Users/acads/Downloads/Research/results/phase2")
SEED = s2.SEED
N_BOOT = s2.N_BOOT
Y_COLS = s2.Y_COLS


# ==============================================================================
# 1. PAIRED UNCERTAINTY HELPERS (200 FSU-BOOT IN INDIA; 160 FAY-SDR IN U.S.)
# ==============================================================================
def make_fsu_boot_indices(fsu_te: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> Tuple[np.ndarray, np.ndarray, int]:
    _, fsu_idx = np.unique(fsu_te, return_inverse=True)
    n_fsu = int(fsu_idx.max()) + 1
    rng = np.random.default_rng(seed)
    idx_mat = rng.integers(0, n_fsu, size=(n_boot, n_fsu))
    return fsu_idx, idx_mat, n_fsu


def eval_discrete_with_reps(
    dataset: str,
    t_tr: np.ndarray,
    t_te: np.ndarray,
    y_tr: np.ndarray,
    y_te: np.ndarray,
    Y_alloc_tr: np.ndarray,
    Y_alloc_te: np.ndarray,
    w_tr_norm: np.ndarray,
    w_te_norm: np.ndarray,
    w_te_raw: np.ndarray,
    n_t: int,
    n_y: int,
    fsu_ctx: Optional[Tuple[np.ndarray, np.ndarray, int]] = None,
    rep_te: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    """Compute point estimates and replicate vectors (200 FSU boot or 160 SDR) for discrete codes."""
    ev = s2.evaluate_discrete_prediction(
        t_tr, t_te, y_tr, y_te, Y_alloc_tr, Y_alloc_te, w_tr_norm, w_te_norm, n_t, n_y
    )
    y_mean_tr = np.average(Y_alloc_tr, axis=0, weights=w_tr_norm)
    cent = np.tile(y_mean_tr, (n_t, 1))
    for ti in range(n_t):
        m = t_tr == ti
        if np.any(m):
            cent[ti] = np.average(Y_alloc_tr[m], axis=0, weights=w_tr_norm[m])
    pred = cent[t_te]
    err_sq = np.sum((Y_alloc_te - pred) ** 2, axis=1)
    y_sq = np.sum(Y_alloc_te ** 2, axis=1)
    jsd_vec = s2.compute_jsd_bits(Y_alloc_te / 1440.0, pred / 1440.0)
    ty_flat = t_te * n_y + y_te

    if dataset == "India":
        fsu_idx, idx_mat, n_fsu = fsu_ctx
        n_b = idx_mat.shape[0]
        fsu_w = np.bincount(fsu_idx, weights=w_te_norm, minlength=n_fsu)
        fsu_t = np.zeros((n_fsu, n_t), dtype=np.float64)
        fsu_ty = np.zeros((n_fsu, n_t * n_y), dtype=np.float64)
        for g in range(n_fsu):
            gm = fsu_idx == g
            fsu_t[g] = np.bincount(t_te[gm], weights=w_te_norm[gm], minlength=n_t)
            fsu_ty[g] = np.bincount(ty_flat[gm], weights=w_te_norm[gm], minlength=n_t * n_y)
        fsu_ty = fsu_ty.reshape(n_fsu, n_t, n_y)
        fsu_sse = np.bincount(fsu_idx, weights=w_te_norm * err_sq, minlength=n_fsu)
        fsu_jsd = np.bincount(fsu_idx, weights=w_te_norm * jsd_vec, minlength=n_fsu)
        fsu_sy2 = np.bincount(fsu_idx, weights=w_te_norm * y_sq, minlength=n_fsu)
        fsu_sy = np.column_stack([
            np.bincount(fsu_idx, weights=w_te_norm * Y_alloc_te[:, k], minlength=n_fsu)
            for k in range(Y_alloc_te.shape[1])
        ])

        ht_r = np.empty(n_b, dtype=np.float64)
        ity_r = np.empty(n_b, dtype=np.float64)
        r2_r = np.empty(n_b, dtype=np.float64)
        jsd_r = np.empty(n_b, dtype=np.float64)
        for b in range(n_b):
            pk = idx_mat[b]
            wb = fsu_w[pk].sum()
            pt_b = fsu_t[pk].sum(axis=0) / wb
            pt_nz = pt_b[pt_b > 0]
            ht_r[b] = -np.sum(pt_nz * np.log2(pt_nz))
            joint_b = fsu_ty[pk].sum(axis=0) / wb
            pt_m = joint_b.sum(axis=1, keepdims=True)
            py_m = joint_b.sum(axis=0, keepdims=True)
            nz = joint_b > 0
            ity_r[b] = np.sum(joint_b[nz] * np.log2(joint_b[nz] / (pt_m @ py_m)[nz]))
            my_b = fsu_sy[pk].sum(axis=0) / wb
            sst_b = fsu_sy2[pk].sum() / wb - np.sum(my_b ** 2)
            r2_r[b] = 1.0 - (fsu_sse[pk].sum() / wb) / sst_b
            jsd_r[b] = fsu_jsd[pk].sum() / wb

        reps = {"H_T_bits": ht_r, "I_TY_bits": ity_r, "alloc_R2": r2_r, "alloc_JSD_bits": jsd_r}
        for k in reps:
            lo, hi = np.percentile(reps[k], [2.5, 97.5])
            ev[f"{k}_ci_low"] = float(lo)
            ev[f"{k}_ci_high"] = float(hi)
            ev[f"{k}_se"] = float(np.std(reps[k], ddof=1))
        return ev, reps

    # US ATUS 2024: 160 Fay SDR replicates
    n_rep = rep_te.shape[1]
    ht_r = np.empty(n_rep, dtype=np.float64)
    ity_r = np.empty(n_rep, dtype=np.float64)
    r2_r = np.empty(n_rep, dtype=np.float64)
    jsd_r = np.empty(n_rep, dtype=np.float64)
    for r in range(n_rep):
        wr = rep_te[:, r]
        wn = wr / np.sum(wr)
        pt = np.bincount(t_te, weights=wn, minlength=n_t)
        pt_nz = pt[pt > 0]
        ht_r[r] = -np.sum(pt_nz * np.log2(pt_nz))
        joint = np.bincount(ty_flat, weights=wn, minlength=n_t * n_y).reshape(n_t, n_y)
        pt_m = joint.sum(axis=1, keepdims=True)
        py_m = joint.sum(axis=0, keepdims=True)
        nz = joint > 0
        ity_r[r] = np.sum(joint[nz] * np.log2(joint[nz] / (pt_m @ py_m)[nz]))
        ym = np.sum(wn[:, None] * Y_alloc_te, axis=0)
        sst = float(np.sum(wn * y_sq) - np.sum(ym ** 2))
        sse = float(np.sum(wn * err_sq))
        r2_r[r] = 1.0 - sse / sst
        jsd_r[r] = float(np.sum(wn * jsd_vec))

    reps = {"H_T_bits": ht_r, "I_TY_bits": ity_r, "alloc_R2": r2_r, "alloc_JSD_bits": jsd_r}
    for k in reps:
        sdr = cc.sdr_replicate_se(ev[k], reps[k])
        ev[f"{k}_ci_low"] = sdr["ci_low"]
        ev[f"{k}_ci_high"] = sdr["ci_high"]
        ev[f"{k}_se"] = sdr["se_sdr"]
    return ev, reps


def eval_continuous_pred_with_ci(
    dataset: str,
    pred_te: np.ndarray,
    Y_alloc_te: np.ndarray,
    w_te_norm: np.ndarray,
    fsu_ctx: Optional[Tuple[np.ndarray, np.ndarray, int]] = None,
    rep_te: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    y_mean_te = np.average(Y_alloc_te, axis=0, weights=w_te_norm)
    sst = float(np.sum(w_te_norm[:, None] * (Y_alloc_te - y_mean_te[None, :]) ** 2))
    err_sq = np.sum((Y_alloc_te - pred_te) ** 2, axis=1)
    y_sq = np.sum(Y_alloc_te ** 2, axis=1)
    jsd_vec = s2.compute_jsd_bits(Y_alloc_te / 1440.0, pred_te / 1440.0)
    r20 = 1.0 - float(np.sum(w_te_norm * err_sq)) / sst
    jsd0 = float(np.sum(w_te_norm * jsd_vec))

    if dataset == "India":
        fsu_idx, idx_mat, n_fsu = fsu_ctx
        n_b = idx_mat.shape[0]
        fsu_w = np.bincount(fsu_idx, weights=w_te_norm, minlength=n_fsu)
        fsu_sse = np.bincount(fsu_idx, weights=w_te_norm * err_sq, minlength=n_fsu)
        fsu_jsd = np.bincount(fsu_idx, weights=w_te_norm * jsd_vec, minlength=n_fsu)
        fsu_sy2 = np.bincount(fsu_idx, weights=w_te_norm * y_sq, minlength=n_fsu)
        fsu_sy = np.column_stack([
            np.bincount(fsu_idx, weights=w_te_norm * Y_alloc_te[:, k], minlength=n_fsu)
            for k in range(Y_alloc_te.shape[1])
        ])
        r2_r = np.empty(n_b, dtype=np.float64)
        jsd_r = np.empty(n_b, dtype=np.float64)
        for b in range(n_b):
            pk = idx_mat[b]
            wb = fsu_w[pk].sum()
            my_b = fsu_sy[pk].sum(axis=0) / wb
            sst_b = fsu_sy2[pk].sum() / wb - np.sum(my_b ** 2)
            r2_r[b] = 1.0 - (fsu_sse[pk].sum() / wb) / sst_b
            jsd_r[b] = fsu_jsd[pk].sum() / wb
        r2_lo, r2_hi = np.percentile(r2_r, [2.5, 97.5])
        jsd_lo, jsd_hi = np.percentile(jsd_r, [2.5, 97.5])
        return {
            "alloc_R2": float(r20), "alloc_R2_ci_low": float(r2_lo), "alloc_R2_ci_high": float(r2_hi),
            "alloc_JSD_bits": float(jsd0), "alloc_JSD_ci_low": float(jsd_lo), "alloc_JSD_ci_high": float(jsd_hi),
        }

    n_rep = rep_te.shape[1]
    r2_r = np.empty(n_rep, dtype=np.float64)
    jsd_r = np.empty(n_rep, dtype=np.float64)
    for r in range(n_rep):
        wn = rep_te[:, r] / np.sum(rep_te[:, r])
        ym = np.sum(wn[:, None] * Y_alloc_te, axis=0)
        sst_r = float(np.sum(wn * y_sq) - np.sum(ym ** 2))
        r2_r[r] = 1.0 - float(np.sum(wn * err_sq)) / sst_r
        jsd_r[r] = float(np.sum(wn * jsd_vec))
    s_r2 = cc.sdr_replicate_se(r20, r2_r)
    s_jsd = cc.sdr_replicate_se(jsd0, jsd_r)
    return {
        "alloc_R2": s_r2["estimate"], "alloc_R2_ci_low": s_r2["ci_low"], "alloc_R2_ci_high": s_r2["ci_high"],
        "alloc_JSD_bits": s_jsd["estimate"], "alloc_JSD_ci_low": s_jsd["ci_low"], "alloc_JSD_ci_high": s_jsd["ci_high"],
    }


def paired_diff_summary(
    dataset: str,
    pt_m: Dict[str, float],
    reps_m: Dict[str, np.ndarray],
    pt_dib: Dict[str, float],
    reps_dib: Dict[str, np.ndarray],
) -> Dict[str, float]:
    out = {}
    for metric in ("alloc_R2", "alloc_JSD_bits", "I_TY_bits", "H_T_bits"):
        d0 = pt_m[metric] - pt_dib[metric]
        dr = reps_m[metric] - reps_dib[metric]
        if dataset == "India":
            lo, hi = np.percentile(dr, [2.5, 97.5])
            se = float(np.std(dr, ddof=1))
        else:
            s = cc.sdr_replicate_se(d0, dr)
            lo, hi, se = s["ci_low"], s["ci_high"], s["se_sdr"]
        out[f"delta_{metric}"] = float(d0)
        out[f"delta_{metric}_se"] = float(se)
        out[f"delta_{metric}_ci_low"] = float(lo)
        out[f"delta_{metric}_ci_high"] = float(hi)
    return out


# ==============================================================================
# 2. PHASE 2 TASK 1: HEAD-TO-HEAD COMPRESSION BENCHMARK AT K_CODE IN {16,32,64,128}
# ==============================================================================
def fit_dib_at_budget(
    p_tr: np.ndarray,
    p_te: np.ndarray,
    y_tr: np.ndarray,
    Y_alloc_tr: np.ndarray,
    w_tr_norm: np.ndarray,
    group_tr: np.ndarray,
    k_code: int,
) -> Tuple[np.ndarray, np.ndarray, int, float]:
    """
    Fit Strouse-Schwab DIB initialized at k_code clusters, choosing beta strictly
    on an inner cluster-grouped 80/20 validation split of train.
    """
    n_y = p_tr.shape[1]
    betas = [2.0, 5.0, 12.0, 30.0, 80.0, 200.0, 600.0]

    def _run_one(p_a, p_b, y_a, y_b, Ya_a, Ya_b, w_a, w_b, beta_list, eval_b: bool = True):
        km = KMeans(n_clusters=k_code, n_init=10, random_state=SEED)
        km.fit(p_a, sample_weight=w_a * len(p_a))
        t_cur = km.labels_.copy()
        res = []
        for beta in sorted(beta_list, reverse=True):
            for _ in range(25):
                qt = np.bincount(t_cur, weights=w_a, minlength=k_code)
                act = np.where(qt > 0)[0]
                qyt = np.zeros((k_code, n_y), dtype=np.float64)
                for t in act:
                    m = t_cur == t
                    qyt[t] = (w_a[m, None] * p_a[m]).sum(axis=0) / qt[t]
                lqt = np.log2(qt[act])[None, :]
                lqyt = np.log2(np.clip(qyt[act], 1e-12, 1.0))
                t_new = act[np.argmin(-lqt - beta * (p_a @ lqyt.T), axis=1)]
                if np.array_equal(t_new, t_cur):
                    break
                t_cur = t_new
            qt = np.bincount(t_cur, weights=w_a, minlength=k_code)
            act = np.where(qt > 0)[0]
            qyt = np.zeros((k_code, n_y), dtype=np.float64)
            for t in act:
                m = t_cur == t
                qyt[t] = (w_a[m, None] * p_a[m]).sum(axis=0) / qt[t]
            lqt = np.log2(qt[act])[None, :]
            lqyt = np.log2(np.clip(qyt[act], 1e-12, 1.0))
            t_b = act[np.argmin(-lqt - beta * (p_b @ lqyt.T), axis=1)]
            amap = {old: new for new, old in enumerate(act)}
            ta_c = pd.Series(t_cur).map(amap).to_numpy(dtype=int)
            tb_c = pd.Series(t_b).map(amap).to_numpy(dtype=int)
            if eval_b:
                ev = cc.eval_generic_prediction(ta_c, tb_c, y_a, y_b, Ya_a, Ya_b, w_a, w_b, len(act), n_y)
                score = ev["alloc_R2"]
            else:
                score = float("nan")
            res.append((beta, score, ta_c, tb_c, len(act)))
        return res

    uniq_g = np.unique(group_tr)
    rng_v = np.random.default_rng(SEED + 202 + k_code)
    perm_g = uniq_g.copy()
    rng_v.shuffle(perm_g)
    val_set = set(perm_g[: max(1, int(round(0.20 * len(perm_g))))].tolist())
    in_val = pd.Series(group_tr).isin(val_set).to_numpy()
    in_tr = ~in_val
    s2.assert_no_split_leakage(group_tr[in_tr], group_tr[in_val], f"DIB_k{k_code}_inner_val")

    w_itr = w_tr_norm[in_tr] / w_tr_norm[in_tr].sum()
    w_ival = w_tr_norm[in_val] / w_tr_norm[in_val].sum()
    val_runs = _run_one(
        p_tr[in_tr], p_tr[in_val], y_tr[in_tr], y_tr[in_val],
        Y_alloc_tr[in_tr], Y_alloc_tr[in_val], w_itr, w_ival, betas, eval_b=True,
    )
    best_beta = max(val_runs, key=lambda item: item[1])[0]

    # Run full annealing trajectory down to best_beta on full train (strictly inside train)
    sub_betas = [b for b in sorted(betas, reverse=True) if b >= best_beta]
    full_runs = _run_one(p_tr, p_te, y_tr, None, Y_alloc_tr, None, w_tr_norm, None, sub_betas, eval_b=False)
    chosen = min(full_runs, key=lambda item: abs(item[0] - best_beta))
    return chosen[2], chosen[3], chosen[4], float(best_beta)


def build_greedy_budget_codes(
    X_tr_df: pd.DataFrame,
    X_te_df: pd.DataFrame,
    y_tr: np.ndarray,
    w_tr_norm: np.ndarray,
    k_budgets: List[int],
    max_steps: int = 8,
) -> Dict[int, Dict[str, Tuple[np.ndarray, np.ndarray, int, str]]]:
    """
    Build greedy raw-attribute forward path strictly on train, returning at each budget K:
      1. Exact prefix (`Greedy_Raw_ExactPrefix`): largest prefix step whose train active cells <= K
      2. Top-K frequency-collapsed prefix (`Greedy_Raw_TopK`): next prefix step keeping top (K-1)
         weighted train cells + OTHER bin so greedy utilizes up to K codes fairly.
    """
    tr_int, te_int, cols, cards = s2.integerize_dataframe(X_tr_df, X_te_df)
    n_y = int(y_tr.max()) + 1
    selected: List[int] = []
    remaining = list(range(len(cols)))
    cur_tr = np.zeros(len(X_tr_df), dtype=np.int64)
    cur_te = np.zeros(len(X_te_df), dtype=np.int64)
    prefixes = []

    for step in range(1, max_steps + 1):
        best_j, best_mi = -1, -1e9
        for j in remaining:
            cand_tr = cur_tr * cards[j] + tr_int[:, j]
            _, inv = np.unique(cand_tr, return_inverse=True)
            kc = int(inv.max()) + 1
            joint = np.bincount(inv * n_y + y_tr, weights=w_tr_norm, minlength=kc * n_y).reshape(kc, n_y)
            pt = joint.sum(axis=1, keepdims=True)
            py = joint.sum(axis=0, keepdims=True)
            nz = joint > 0
            mi = float(np.sum(joint[nz] * np.log2(joint[nz] / (pt @ py)[nz])))
            pen = mi - 0.5 * (kc * (n_y - 1)) * math.log2(len(X_tr_df)) / len(X_tr_df)
            if pen > best_mi:
                best_mi, best_j = pen, j
        selected.append(best_j)
        remaining.remove(best_j)
        cur_tr = cur_tr * cards[best_j] + tr_int[:, best_j]
        cur_te = cur_te * cards[best_j] + te_int[:, best_j]
        n_uniq_tr = int(len(np.unique(cur_tr)))
        prefixes.append({
            "step": step,
            "cols": [cols[s] for s in selected],
            "tr_raw": cur_tr.copy(),
            "te_raw": cur_te.copy(),
            "n_uniq_tr": n_uniq_tr,
        })

    out: Dict[int, Dict[str, Tuple[np.ndarray, np.ndarray, int, str]]] = {}
    for K in k_budgets:
        le_list = [p for p in prefixes if p["n_uniq_tr"] <= K]
        pref_exact = le_list[-1] if le_list else prefixes[0]
        # Pure mapping with unseen bucket for ExactPrefix
        uniq_ex = np.unique(pref_exact["tr_raw"])
        map_ex = {v: i for i, v in enumerate(uniq_ex)}
        t_tr_ex = pd.Series(pref_exact["tr_raw"]).map(map_ex).to_numpy(dtype=int)
        unk_ex = len(uniq_ex)
        t_te_ex = pd.Series(pref_exact["te_raw"]).map(map_ex).fillna(unk_ex).to_numpy(dtype=int)
        n_t_ex = unk_ex + 1

        # Top-K merge on first prefix reaching >= K cells (or deepest available)
        ge_list = [p for p in prefixes if p["n_uniq_tr"] >= K]
        pref_top = ge_list[0] if ge_list else prefixes[-1]
        vc_w = pd.Series(w_tr_norm).groupby(pref_top["tr_raw"]).sum().sort_values(ascending=False)
        keep_vals = vc_w.index[: max(1, K - 1)].tolist()
        map_top = {v: i for i, v in enumerate(keep_vals)}
        other_id = len(keep_vals)
        t_tr_top = pd.Series(pref_top["tr_raw"]).map(map_top).fillna(other_id).to_numpy(dtype=int)
        t_te_top = pd.Series(pref_top["te_raw"]).map(map_top).fillna(other_id).to_numpy(dtype=int)
        n_t_top = other_id + 1

        out[K] = {
            "Greedy_Raw_ExactPrefix": (t_tr_ex, t_te_ex, n_t_ex, "+".join(pref_exact["cols"])),
            "Greedy_Raw_TopK": (t_tr_top, t_te_top, n_t_top, "+".join(pref_top["cols"])),
        }
    return out


def run_dataset_phase2_suite(
    dataset_name: str,
    df: pd.DataFrame,
    x_cols: List[str],
    is_tr: np.ndarray,
    is_te: np.ndarray,
    group_tr: np.ndarray,
    fsu_ctx: Optional[Tuple[np.ndarray, np.ndarray, int]],
    rep_te: Optional[np.ndarray],
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """Run Task 1 (Head-to-Head + Direct-HGBR) and Task 2 (K in {5,10,20,40}) on one dataset."""
    print(f"\n=== Phase 2 Suite [{dataset_name}] (n={len(df):,}, tr={is_tr.sum():,}, te={is_te.sum():,}) ===")
    X_base = df[x_cols].fillna("__NA__").copy()
    X_tr = X_base.iloc[is_tr].reset_index(drop=True)
    X_te = X_base.iloc[is_te].reset_index(drop=True)
    w_raw = df["w_raw"].astype(float).to_numpy()
    w_tr_r, w_te_r = w_raw[is_tr], w_raw[is_te]
    w_tr_n, w_te_n = w_tr_r / w_tr_r.sum(), w_te_r / w_te_r.sum()
    Y_alloc = df[Y_COLS].astype(float).to_numpy()
    Y_tr, Y_te = Y_alloc[is_tr], Y_alloc[is_te]

    # Direct multi-output continuous regression baseline (NO discrete archetypes!)
    print(f"  [{dataset_name}] Fitting Direct-HGBR (9 continuous ICATUS outputs, 5-fold OOF)...")
    oof_direct, te_direct = s2.fit_eval_direct_hgbr_oof(X_tr, X_te, Y_tr, w_tr_r, group_tr)
    direct_ci = eval_continuous_pred_with_ci(dataset_name, te_direct, Y_te, w_te_n, fsu_ctx=fsu_ctx, rep_te=rep_te)
    print(f"  [{dataset_name}] Direct-HGBR: R^2={direct_ci['alloc_R2']:.4f} [{direct_ci['alloc_R2_ci_low']:.4f}, {direct_ci['alloc_R2_ci_high']:.4f}], JSD={direct_ci['alloc_JSD_bits']:.4f}")

    # K=10 base archetypes for Task 1 Head-to-Head comparison
    y10 = s2.build_y_targets(Y_tr, Y_te, w_tr_n, w_te_n, k_arch=10)
    oof_p10, te_p10 = s2.fit_calibrated_predictor_oof(X_tr, X_te, y10["y_arch_tr"], w_tr_r, group_tr, n_classes=10)
    full_arch_pred10 = te_p10 @ y10["arch_centroids_tr"]
    full_arch_ci10 = eval_continuous_pred_with_ci(dataset_name, full_arch_pred10, Y_te, w_te_n, fsu_ctx=fsu_ctx, rep_te=rep_te)

    baseline_rows = [
        {"dataset": dataset_name, "baseline": "Direct_HGBR_9out", **direct_ci},
        {"dataset": dataset_name, "baseline": "Archetype_HGB_K10", **full_arch_ci10},
    ]

    k_budgets = [16, 32, 64, 128]
    greedy_map = build_greedy_budget_codes(X_tr, X_te, y10["y_arch_tr"], w_tr_n, k_budgets, max_steps=8)

    head_rows = []
    for K in k_budgets:
        # (a) DIB
        t_tr_d, t_te_d, nt_d, beta_d = fit_dib_at_budget(
            oof_p10, te_p10, y10["y_arch_tr"], Y_tr, w_tr_n, group_tr, K
        )
        ev_d, reps_d = eval_discrete_with_reps(
            dataset_name, t_tr_d, t_te_d, y10["y_arch_tr"], y10["y_arch_te"],
            Y_tr, Y_te, w_tr_n, w_te_n, w_te_r, nt_d, 10, fsu_ctx=fsu_ctx, rep_te=rep_te
        )
        head_rows.append({
            "dataset": dataset_name, "K_budget": K, "method": "DIB",
            "config_detail": f"beta_val={beta_d}", **ev_d,
            "delta_alloc_R2": 0.0, "delta_alloc_R2_se": 0.0, "delta_alloc_R2_ci_low": 0.0, "delta_alloc_R2_ci_high": 0.0,
            "delta_alloc_JSD_bits": 0.0, "delta_alloc_JSD_bits_se": 0.0, "delta_alloc_JSD_bits_ci_low": 0.0, "delta_alloc_JSD_bits_ci_high": 0.0,
            "delta_I_TY_bits": 0.0, "delta_I_TY_bits_se": 0.0, "delta_I_TY_bits_ci_low": 0.0, "delta_I_TY_bits_ci_high": 0.0,
            "delta_H_T_bits": 0.0, "delta_H_T_bits_se": 0.0, "delta_H_T_bits_ci_low": 0.0, "delta_H_T_bits_ci_high": 0.0,
        })

        # (b) Weighted k-means on OOF posterior vectors p_hat(y|x)
        km_p = KMeans(n_clusters=K, n_init=10, random_state=SEED)
        km_p.fit(oof_p10, sample_weight=w_tr_n * len(oof_p10))
        ev_kp, reps_kp = eval_discrete_with_reps(
            dataset_name, km_p.labels_, km_p.predict(te_p10), y10["y_arch_tr"], y10["y_arch_te"],
            Y_tr, Y_te, w_tr_n, w_te_n, w_te_r, K, 10, fsu_ctx=fsu_ctx, rep_te=rep_te
        )
        diff_kp = paired_diff_summary(dataset_name, ev_kp, reps_kp, ev_d, reps_d)
        head_rows.append({"dataset": dataset_name, "K_budget": K, "method": "KM_Posteriors", "config_detail": f"K={K}", **ev_kp, **diff_kp})

        # (c) Weighted k-means on OOF Direct-HGBR predictions Y_hat_direct(x)
        km_dir = KMeans(n_clusters=K, n_init=10, random_state=SEED)
        km_dir.fit(oof_direct, sample_weight=w_tr_n * len(oof_direct))
        ev_kd, reps_kd = eval_discrete_with_reps(
            dataset_name, km_dir.labels_, km_dir.predict(te_direct), y10["y_arch_tr"], y10["y_arch_te"],
            Y_tr, Y_te, w_tr_n, w_te_n, w_te_r, K, 10, fsu_ctx=fsu_ctx, rep_te=rep_te
        )
        diff_kd = paired_diff_summary(dataset_name, ev_kd, reps_kd, ev_d, reps_d)
        head_rows.append({"dataset": dataset_name, "K_budget": K, "method": "KM_DirectPred", "config_detail": f"K={K}", **ev_kd, **diff_kd})

        # (d) Greedy raw attribute subsets (ExactPrefix & TopK merge)
        for g_name, (tg_tr, tg_te, nt_g, g_cols_str) in greedy_map[K].items():
            ev_g, reps_g = eval_discrete_with_reps(
                dataset_name, tg_tr, tg_te, y10["y_arch_tr"], y10["y_arch_te"],
                Y_tr, Y_te, w_tr_n, w_te_n, w_te_r, nt_g, 10, fsu_ctx=fsu_ctx, rep_te=rep_te
            )
            diff_g = paired_diff_summary(dataset_name, ev_g, reps_g, ev_d, reps_d)
            head_rows.append({"dataset": dataset_name, "K_budget": K, "method": g_name, "config_detail": g_cols_str, **ev_g, **diff_g})

        print(
            f"  [Head-to-Head K={K:3d}] DIB R2={ev_d['alloc_R2']:.4f} (H={ev_d['H_T_bits']:.2f}b) | "
            f"KM_Post={ev_kp['alloc_R2']:.4f} (d={diff_kp['delta_alloc_R2']:+.4f}) | "
            f"KM_Dir={ev_kd['alloc_R2']:.4f} (d={diff_kd['delta_alloc_R2']:+.4f})"
        )

    # Task 2: Archetype Granularity Sensitivity K in {5, 10, 20, 40}
    gran_rows = []
    for K_arch in [5, 10, 20, 40]:
        if K_arch == 10:
            yk, oof_pk, te_pk, full_ci_k = y10, oof_p10, te_p10, full_arch_ci10
        else:
            yk = s2.build_y_targets(Y_tr, Y_te, w_tr_n, w_te_n, k_arch=K_arch)
            oof_pk, te_pk = s2.fit_calibrated_predictor_oof(X_tr, X_te, yk["y_arch_tr"], w_tr_r, group_tr, n_classes=K_arch)
            pred_fk = te_pk @ yk["arch_centroids_tr"]
            full_ci_k = eval_continuous_pred_with_ci(dataset_name, pred_fk, Y_te, w_te_n, fsu_ctx=fsu_ctx, rep_te=rep_te)

        h_y_te = s2.weighted_entropy_bits(yk["y_arch_te"], w_te_n)
        full_acc_k = float(np.sum(w_te_n[np.argmax(te_pk, axis=1) == yk["y_arch_te"]]))

        # Saturation check up to 128 codes (<= 7 bits) via inner-val DIB and KM_Posteriors(K_code=128)
        t_tr_dk, t_te_dk, nt_dk, beta_dk = fit_dib_at_budget(
            oof_pk, te_pk, yk["y_arch_tr"], Y_tr, w_tr_n, group_tr, 128
        )
        ev_dk, _ = eval_discrete_with_reps(
            dataset_name, t_tr_dk, t_te_dk, yk["y_arch_tr"], yk["y_arch_te"],
            Y_tr, Y_te, w_tr_n, w_te_n, w_te_r, nt_dk, K_arch, fsu_ctx=fsu_ctx, rep_te=rep_te
        )
        km_128 = KMeans(n_clusters=128, n_init=10, random_state=SEED)
        km_128.fit(oof_pk, sample_weight=w_tr_n * len(oof_pk))
        ev_km128, _ = eval_discrete_with_reps(
            dataset_name, km_128.labels_, km_128.predict(te_pk), yk["y_arch_tr"], yk["y_arch_te"],
            Y_tr, Y_te, w_tr_n, w_te_n, w_te_r, 128, K_arch, fsu_ctx=fsu_ctx, rep_te=rep_te
        )

        gran_rows.append({
            "dataset": dataset_name,
            "K_arch": K_arch,
            "R2_basis_te": float(yk["arch_r2_te"]),
            "H_w_Y_arch_te": h_y_te,
            "full_X_arch_acc": full_acc_k,
            "full_X_alloc_R2": full_ci_k["alloc_R2"],
            "full_X_alloc_R2_ci_low": full_ci_k["alloc_R2_ci_low"],
            "full_X_alloc_R2_ci_high": full_ci_k["alloc_R2_ci_high"],
            "full_X_JSD_bits": full_ci_k["alloc_JSD_bits"],
            "direct_HGBR_R2": direct_ci["alloc_R2"],
            "dib128_beta_val": beta_dk,
            "dib128_active_codes": ev_dk["active_codes_te"],
            "dib128_H_T_bits": ev_dk["H_T_bits"],
            "dib128_I_TY_bits": ev_dk["I_TY_bits"],
            "dib128_alloc_R2": ev_dk["alloc_R2"],
            "dib128_alloc_R2_ci_low": ev_dk["alloc_R2_ci_low"],
            "dib128_alloc_R2_ci_high": ev_dk["alloc_R2_ci_high"],
            "dib128_JSD_bits": ev_dk["alloc_JSD_bits"],
            "km_post128_H_T_bits": ev_km128["H_T_bits"],
            "km_post128_alloc_R2": ev_km128["alloc_R2"],
            "km_post128_JSD_bits": ev_km128["alloc_JSD_bits"],
        })
        print(
            f"  [Granularity K={K_arch:2d}] R2_basis={yk['arch_r2_te']:.3f} | FullR2={full_ci_k['alloc_R2']:.4f} | "
            f"DIB<=128 H_T={ev_dk['H_T_bits']:.2f}b R2={ev_dk['alloc_R2']:.4f} | KM_Post128 R2={ev_km128['alloc_R2']:.4f}"
        )

    return baseline_rows, head_rows, gran_rows


# ==============================================================================
# 3. PHASE 2 TASK 3: INDIA EQUAL_SPLIT VS MAJOR_ONLY ROBUSTNESS
# ==============================================================================
def run_india_equal_split_robustness(ind_maj: pd.DataFrame) -> Dict:
    print("\n=== Phase 2 Task 3: India Simultaneous-Activity Robustness (equal_split vs major_only) ===")
    ind_eq = pd.read_csv(PROC_DIR / "india_tus2024_equal_split_harmonized.csv.gz", dtype=str, keep_default_na=False)
    for c in [c for c in ind_eq.columns if c.startswith("x_")]:
        ind_eq[c] = ind_eq[c].replace({"": "__NA__", "nan": "__NA__", "None": "__NA__"})

    assert np.array_equal(ind_maj["person_id"].to_numpy(), ind_eq["person_id"].to_numpy()), "Person ID order mismatch!"

    x_cols = [c for c in ind_maj.columns if c.startswith("x_")]
    fsu_codes = ind_maj["person_id"].str.split("_", n=1, expand=True)[0].to_numpy()
    is_tr, is_te = s2.make_fsu_stratified_split(ind_maj[x_cols].fillna("__NA__"), fsu_codes, test_frac=0.20, seed=SEED)
    w_raw = ind_maj["w_raw"].astype(float).to_numpy()
    w_full_n = w_raw / w_raw.sum()
    w_tr_r, w_te_r = w_raw[is_tr], w_raw[is_te]
    w_tr_n, w_te_n = w_tr_r / w_tr_r.sum(), w_te_r / w_te_r.sum()

    # Mean daily minutes across all 9 ICATUS divisions + FSU bootstrap CIs
    mean_rows = []
    for ycol in Y_COLS:
        ym_maj = ind_maj[ycol].astype(float).to_numpy()
        ym_eq = ind_eq[ycol].astype(float).to_numpy()
        ci_maj = s2.fsu_cluster_bootstrap_ci(ym_maj, w_raw, fsu_codes)
        ci_eq = s2.fsu_cluster_bootstrap_ci(ym_eq, w_raw, fsu_codes)
        ci_diff = s2.fsu_cluster_bootstrap_ci(ym_eq - ym_maj, w_raw, fsu_codes)
        mean_rows.append({
            "division": ycol,
            "major_only_min": ci_maj["estimate"],
            "major_only_ci_low": ci_maj["ci_low"],
            "major_only_ci_high": ci_maj["ci_high"],
            "equal_split_min": ci_eq["estimate"],
            "equal_split_ci_low": ci_eq["ci_low"],
            "equal_split_ci_high": ci_eq["ci_high"],
            "diff_eq_minus_maj_min": ci_diff["estimate"],
            "diff_ci_low": ci_diff["ci_low"],
            "diff_ci_high": ci_diff["ci_high"],
        })
        print(f"  [{ycol:22s}] major={ci_maj['estimate']:6.2f}m vs equal_split={ci_eq['estimate']:6.2f}m (diff={ci_diff['estimate']:+.2f}m)")
    pd.DataFrame(mean_rows).to_csv(OUT_DIR / "india_equal_split_means.csv", index=False)

    # Full modeling comparison on identical FSU split
    X_tr = ind_eq[x_cols].fillna("__NA__").iloc[is_tr].reset_index(drop=True)
    X_te = ind_eq[x_cols].fillna("__NA__").iloc[is_te].reset_index(drop=True)
    Y_maj = ind_maj[Y_COLS].astype(float).to_numpy()
    Y_eq = ind_eq[Y_COLS].astype(float).to_numpy()

    fsu_ctx = make_fsu_boot_indices(fsu_codes[is_te])

    # Run Direct-HGBR, HGB Arch K=10, and DIB curve on equal_split
    _, te_dir_eq = s2.fit_eval_direct_hgbr_oof(X_tr, X_te, Y_eq[is_tr], w_tr_r, fsu_codes[is_tr])
    dir_eq_ci = eval_continuous_pred_with_ci("India", te_dir_eq, Y_eq[is_te], w_te_n, fsu_ctx=fsu_ctx)

    y_eq_arch = s2.build_y_targets(Y_eq[is_tr], Y_eq[is_te], w_tr_n, w_te_n, k_arch=10)
    oof_eq, te_eq = s2.fit_calibrated_predictor_oof(X_tr, X_te, y_eq_arch["y_arch_tr"], w_tr_r, fsu_codes[is_tr], n_classes=10)
    full_eq_pred = te_eq @ y_eq_arch["arch_centroids_tr"]
    full_eq_ci = eval_continuous_pred_with_ci("India", full_eq_pred, Y_eq[is_te], w_te_n, fsu_ctx=fsu_ctx)
    full_eq_acc = float(np.sum(w_te_n[np.argmax(te_eq, axis=1) == y_eq_arch["y_arch_te"]]))

    betas = [0.8, 1.2, 1.7, 2.5, 5.0, 12.0, 20.0, 40.0, 80.0, 150.0]
    dib_eq = s2.run_dib_sweep(
        oof_eq, te_eq, y_eq_arch["y_arch_tr"], y_eq_arch["y_arch_te"],
        Y_eq[is_tr], Y_eq[is_te], w_tr_n, w_te_n, fsu_codes[is_te],
        betas=betas, m_max=128, compute_ci=True, fsu_tr=fsu_codes[is_tr],
    )
    for r in dib_eq:
        r["slot_mode"] = "equal_split"
    dib_maj = pd.read_csv("/Users/acads/Downloads/Research/results/stage2/ib_dib_curve.csv")
    dib_maj["slot_mode"] = "major_only"
    pd.concat([dib_maj, pd.DataFrame(dib_eq)], ignore_index=True).to_csv(OUT_DIR / "india_equal_split_vs_major_dib.csv", index=False)

    eq_summary = {
        "y_arch_k10_basis_R2_te": float(y_eq_arch["arch_r2_te"]),
        "full_X_arch_acc_te": full_eq_acc,
        "full_X_arch_R2_te": full_eq_ci,
        "direct_HGBR_R2_te": dir_eq_ci,
        "dib_val_selected_le6b": max([r for r in dib_eq if r.get("val_H_T_bits", 99.0) <= 6.2] or dib_eq, key=lambda r: r.get("val_alloc_R2", -1e9)),
    }
    print(f"  [equal_split summary] Direct-HGBR R2={dir_eq_ci['alloc_R2']:.4f} | Arch-K10 Full R2={full_eq_ci['alloc_R2']:.4f} | DIB(<=6.2b) H_T={eq_summary['dib_val_selected_le6b']['H_T_bits']:.2f}b R2={eq_summary['dib_val_selected_le6b']['alloc_R2']:.4f}")
    return {"mean_minutes": mean_rows, "model_summary": eq_summary}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load India major_only
    ind_df = pd.read_csv(PROC_DIR / "india_tus2024_harmonized.csv.gz", dtype=str, keep_default_na=False)
    for c in [c for c in ind_df.columns if c.startswith("x_")]:
        ind_df[c] = ind_df[c].replace({"": "__NA__", "nan": "__NA__", "None": "__NA__"})
    in_x_cols = [c for c in ind_df.columns if c.startswith("x_")]
    fsu_in = ind_df["person_id"].str.split("_", n=1, expand=True)[0].to_numpy()
    in_tr, in_te = s2.make_fsu_stratified_split(ind_df[in_x_cols].fillna("__NA__"), fsu_in, test_frac=0.20, seed=SEED)
    in_fsu_ctx = make_fsu_boot_indices(fsu_in[in_te])

    # Load US ATUS 2024
    us_df = pd.read_csv(PROC_DIR / "us_atus2024_harmonized.csv.gz", dtype=str, keep_default_na=False)
    for c in [c for c in us_df.columns if c.startswith("x_")]:
        us_df[c] = us_df[c].replace({"": "__NA__", "nan": "__NA__", "None": "__NA__"})
    us_x_cols = [c for c in us_df.columns if c.startswith("x_") and c not in {"x_race_6cat", "x_division_code"}]
    rep_npz = np.load(PROC_DIR / "us_atus2024_repwgts.npz", allow_pickle=False)
    assert np.array_equal(rep_npz["tucaseid"].astype(str), us_df["person_id"].astype(str).to_numpy())
    rep_all = rep_npz["rep_weights"].astype(np.float64)
    us_strata = (us_df["x_region_code"].astype(str) + "_" + us_df["x_employment_code"].astype(str)).to_numpy()
    us_tr, us_te = cc.make_stratified_person_split(us_strata, test_frac=0.20, seed=SEED)
    us_group_tr = np.arange(int(us_tr.sum()))

    # Run Tasks 1 & 2 on India and US ATUS 2024
    b_in, h_in, g_in = run_dataset_phase2_suite(
        "India", ind_df, in_x_cols, in_tr, in_te, fsu_in[in_tr], fsu_ctx=in_fsu_ctx, rep_te=None
    )
    b_us, h_us, g_us = run_dataset_phase2_suite(
        "US_ATUS_2024", us_df, us_x_cols, us_tr, us_te, us_group_tr, fsu_ctx=None, rep_te=rep_all[us_te]
    )

    pd.DataFrame(b_in + b_us).to_csv(OUT_DIR / "direct_vs_archetype_baselines.csv", index=False)
    pd.DataFrame(h_in + h_us).to_csv(OUT_DIR / "head_to_head_compression.csv", index=False)
    pd.DataFrame(g_in + g_us).to_csv(OUT_DIR / "archetype_granularity.csv", index=False)

    # Task 3: equal_split vs major_only on India
    eq_res = run_india_equal_split_robustness(ind_df)

    master = {
        "direct_vs_archetype_baselines": b_in + b_us,
        "head_to_head_compression": h_in + h_us,
        "archetype_granularity": g_in + g_us,
        "india_equal_split_robustness": eq_res,
    }
    with open(OUT_DIR / "phase2_stress_test_results.json", "w") as f:
        json.dump(master, f, indent=2)
    print(f"\n[DONE] All Phase 2 stress-test outputs saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
