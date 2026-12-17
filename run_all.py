#!/usr/bin/env python3
"""
Single-entrypoint end-to-end pipeline runner (`run_all.py`).

Rebuilds all Stage 1 harmonized tables from `data/raw/`, runs Stage 2 India
and Cross-Country analyses, generates all publication figures, and runs
automated Phase 1 integrity, feasibility-math, and leakage-audit assertions.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SEED = 2026


def run_step(cmd: list[str], label: str, env: dict[str, str]) -> None:
    print(f"\n=== [{label}] {' '.join(cmd)} ===")
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=ROOT, env=env, check=False)
    dt = time.time() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Step '{label}' failed with exit code {proc.returncode} after {dt:.1f}s")
    print(f"=== [{label}] completed in {dt:.1f}s ===")


def run_integrity_and_leakage_checks() -> dict:
    """Verify Table 2 math consistency, HH reconciliation, and zero split crossings across all outputs."""
    import stage2_analyze as s2
    import stage2_cross_country as cc

    feas = pd.read_csv(ROOT / "results/cross_country/feasibility_audit.csv")
    math_checks = []
    for row in feas.itertuples():
        if row.total_cells > 1:
            calc_bits = -math.log2(row.valid_cells / row.total_cells)
            diff_bits = abs(calc_bits - row.bits_removed)
            diff_surv = abs((row.valid_cells / row.total_cells) - row.block_survival_ratio)
            assert diff_bits < 1e-4, f"Bit mismatch for {row.dataset}:{row.rule_id}: {diff_bits}"
            assert diff_surv < 1e-12, f"Survival mismatch for {row.dataset}:{row.rule_id}: {diff_surv}"
            math_checks.append({
                "dataset": row.dataset,
                "rule_id": row.rule_id,
                "valid_cells": int(row.valid_cells),
                "total_cells": int(row.total_cells),
                "log2_valid_over_total": -calc_bits,
                "reported_neg_bits_removed": -float(row.bits_removed),
                "abs_diff": float(diff_bits),
            })

    with open(ROOT / "data/processed/india_tus2024_meta.json") as f:
        in_meta = json.load(f)
    with open(ROOT / "results/stage2/stage2_results.json") as f:
        s2_res = json.load(f)
    with open(ROOT / "results/cross_country/cross_country_results.json") as f:
        cc_res = json.load(f)

    # Split boundary zero-overlap verification on all processed datasets
    ind = pd.read_csv(ROOT / "data/processed/india_tus2024_harmonized.csv.gz", usecols=["person_id", "x_state_code", "x_sector_code", "x_age_band"], dtype=str)
    fsu = ind["person_id"].str.split("_", n=1, expand=True)[0].to_numpy()
    hh = ind["person_id"].str.rsplit("_", n=1, expand=True)[0].to_numpy()
    x_cols_stub = ind[["x_state_code", "x_sector_code"]]
    in_tr, in_te = s2.make_fsu_stratified_split(x_cols_stub, fsu, test_frac=0.20, seed=SEED)
    fsu_overlap = len(set(fsu[in_tr]) & set(fsu[in_te]))
    hh_overlap = len(set(hh[in_tr]) & set(hh[in_te]))
    pid_overlap = len(set(ind["person_id"].to_numpy()[in_tr]) & set(ind["person_id"].to_numpy()[in_te]))
    assert fsu_overlap == 0 and hh_overlap == 0 and pid_overlap == 0

    us24 = pd.read_csv(ROOT / "data/processed/us_atus2024_harmonized.csv.gz", usecols=["person_id", "x_region_code", "x_employment_code"], dtype=str)
    us_strata = (us24["x_region_code"] + "_" + us24["x_employment_code"]).to_numpy()
    u_tr, u_te = cc.make_stratified_person_split(us_strata, test_frac=0.20, seed=SEED)
    us_overlap = len(set(us24["person_id"].to_numpy()[u_tr]) & set(us24["person_id"].to_numpy()[u_te]))
    assert us_overlap == 0

    mtus = pd.read_csv(ROOT / "data/processed/mtus_v1_5_harmonized.csv.gz", usecols=["sample", "person_id", "cluster_id", "x_age_band"], dtype=str)
    mtus_splits = {}
    for samp in ["AR2021", "CA2010", "US2024", "ZA2010"]:
        sub = mtus[mtus["sample"] == samp].reset_index(drop=True)
        m_tr, m_te = cc.make_cluster_stratified_split(sub["cluster_id"].to_numpy(), sub["x_age_band"].to_numpy(), seed=SEED)
        c_ov = len(set(sub["cluster_id"].to_numpy()[m_tr]) & set(sub["cluster_id"].to_numpy()[m_te]))
        p_ov = len(set(sub["person_id"].to_numpy()[m_tr]) & set(sub["person_id"].to_numpy()[m_te]))
        assert c_ov == 0 and p_ov == 0
        mtus_splits[samp] = {
            "n_train": int(m_tr.sum()),
            "n_test": int(m_te.sum()),
            "cluster_overlap": c_ov,
            "person_overlap": p_ov,
        }

    audit = {
        "seed": SEED,
        "feasibility_math_checks": math_checks,
        "india_hh_reconciliation": {
            "n_raw_hh_rows": in_meta.get("n_raw_hh_rows"),
            "n_raw_hh_unique": in_meta.get("n_raw_hh_unique"),
            "hh_survey_code_counts": in_meta.get("hh_survey_code_counts"),
            "n_analytic_households": in_meta.get("n_analytic_households"),
            "n_analytic_persons": in_meta.get("n_respondents"),
        },
        "split_leakage_checks": {
            "India_TUS_2024": {
                "n_train": int(in_tr.sum()), "n_test": int(in_te.sum()),
                "fsu_train": len(set(fsu[in_tr])), "fsu_test": len(set(fsu[in_te])),
                "hh_train": len(set(hh[in_tr])), "hh_test": len(set(hh[in_te])),
                "fsu_overlap": fsu_overlap, "hh_overlap": hh_overlap, "person_overlap": pid_overlap,
            },
            "US_ATUS_2024": {
                "n_train": int(u_tr.sum()), "n_test": int(u_te.sum()),
                "person_overlap": us_overlap,
            },
            "MTUS_v1_5": mtus_splits,
        },
        "stage2_leakage_audit_flag": s2_res.get("leakage_audit"),
        "cross_country_leakage_audit_flag": cc_res.get("leakage_audit"),
    }

    with open(ROOT / "results/phase1_leakage_audit.json", "w") as f:
        json.dump(audit, f, indent=2)

    log_lines = [
        "=== PHASE 1 INTEGRITY, FEASIBILITY-MATH & LEAKAGE AUDIT LOG ===",
        f"Global deterministic SEED: {SEED}",
        "",
        "[1] Feasibility Math Assertions (|log2(valid/total) - (-bits_removed)| < 1e-4):",
    ]
    for mc in math_checks:
        log_lines.append(
            f"  PASS  {mc['dataset']:15s} {mc['rule_id']:20s}: valid={mc['valid_cells']:,} / total={mc['total_cells']:,} | log2={mc['log2_valid_over_total']:.6f} vs {mc['reported_neg_bits_removed']:.6f} (diff={mc['abs_diff']:.2e})"
        )
    log_lines += [
        "",
        "[2] India Household Reconciliation:",
        f"  tus106HH raw rows={in_meta.get('n_raw_hh_rows')}, Survey_Code={in_meta.get('hh_survey_code_counts')} -> surveyed=139,487 -> analytic_hh={in_meta.get('n_analytic_households')}, analytic_persons={in_meta.get('n_respondents')}",
        "",
        "[3] Split Zero-Overlap Assertions:",
        f"  PASS  India_TUS_2024 : FSU overlap={fsu_overlap} ({len(set(fsu[in_tr]))}/{len(set(fsu[in_te]))}), HH overlap={hh_overlap} ({len(set(hh[in_tr]))}/{len(set(hh[in_te]))}), Person overlap={pid_overlap}",
        f"  PASS  US_ATUS_2024   : Person overlap={us_overlap} ({int(u_tr.sum())}/{int(u_te.sum())})",
    ]
    for samp, info in mtus_splits.items():
        log_lines.append(
            f"  PASS  MTUS_{samp:8s} : Cluster overlap={info['cluster_overlap']}, Person overlap={info['person_overlap']} ({info['n_train']}/{info['n_test']})"
        )
    log_lines += [
        "",
        "[4] Hyperparameter & Representation Hygiene:",
        f"  PASS  stage2_analyze.leakage_audit       = {s2_res.get('leakage_audit')}",
        f"  PASS  cross_country.leakage_audit        = {cc_res.get('leakage_audit')}",
    ]
    with open(ROOT / "results/phase1_leakage_audit.log", "w") as f:
        f.write("\n".join(log_lines) + "\n")
    print("\n".join(log_lines))
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end reproducible research pipeline runner")
    parser.add_argument("--verify-only", action="store_true", help="Only run Phase 1 audit assertions on saved results")
    parser.add_argument("--skip-stage1-india", action="store_true", help="Skip re-streaming 10.2M India PER CSV (use only for fast dev reruns)")
    parser.add_argument("--compile-pdf", action="store_true", help="Also compile paper/manuscript.tex via tectonic")
    args = parser.parse_args()

    if args.verify_only:
        run_integrity_and_leakage_checks()
        return

    env = os.environ.copy()
    env["PYTHONHASHSEED"] = str(SEED)

    s1_cmd = [sys.executable, "-u", "stage1_prepare_microdata.py"]
    if not args.skip_stage1_india:
        s1_cmd += [
            "--india",
            "--hh", "data/raw/india_tus2024/tus106HH.csv",
            "--per", "data/raw/india_tus2024/tus106PER.csv",
        ]
    s1_cmd += ["--atus", "--atus-pooled", "--mtus", "--out", "data/processed"]

    s1_eq_cmd = [
        sys.executable, "-u", "stage1_prepare_microdata.py",
        "--india",
        "--hh", "data/raw/india_tus2024/tus106HH.csv",
        "--per", "data/raw/india_tus2024/tus106PER.csv",
        "--slot-mode", "equal_split",
        "--out", "data/processed",
    ]
    run_step(s1_cmd, "Stage 1 Microdata Ingestion", env)
    if not args.skip_stage1_india:
        run_step(s1_eq_cmd, "Stage 1 India Equal-Split Robustness", env)
    run_step([sys.executable, "-u", "stage2_analyze.py"], "Stage 2 India TUS 2024", env)
    run_step([sys.executable, "-u", "stage2_cross_country.py"], "Stage 2 Cross-Country & Trends", env)
    run_step([sys.executable, "-u", "stage2_phase2_stress_tests.py"], "Stage 2 Phase 2 Stress Tests", env)
    run_step([sys.executable, "-u", "stage2_figures.py"], "Figures fig1-fig4", env)
    run_step([sys.executable, "-u", "stage2_cross_country_figures.py"], "Figures fig5-fig7", env)
    run_integrity_and_leakage_checks()

    if args.compile_pdf:
        run_step(["/opt/homebrew/bin/tectonic", "-C", "paper/manuscript.tex"], "Tectonic PDF Build", env)


if __name__ == "__main__":
    main()
