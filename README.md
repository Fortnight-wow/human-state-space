# Bounding the Reachable Human State Space: Empirical Entropy Cascades, Direct Regression Baselines, and Outcome-Conditioned Persona Compression

The question that started this project: how many genuinely distinct human states exist once survey rules and correlations are accounted for and how many of those bits actually matter for predicting daily life?


## Summary

Despite nominal demographic Cartesian spaces spanning $10^{15}$ to $10^{23}$ states, empirical analyses across India's Time Use Survey 2024 ($n = 450{,}457$), the U.S. BLS American Time Use Survey 2024 ($n = 7{,}669$), IPUMS MTUS v1.5 ($n = 75{,}676$), and pooled ATUS 2003–2025 ($n = 258{,}954$) show that audited structural survey gates ($5.3$–$11.4$ bits), marginal skew, and statistical dependence yield convex autoregressive cross-entropy upper bounds (`AR-Logit`) of $26.03$–$34.05$ bits, while unconditioned Chow–Liu entropy shifts sharply under raw-bin refinement ($+6.47$ to $+7.87$ bits). Direct multi-output gradient-boosted regression (`Direct-HGBR`) establishes the full-attribute continuous baseline for predicting 9-division daily time allocations ($R^2 = 0.6980$ India; $0.3306$ U.S.), and plain weighted $k$-means quantization on out-of-fold continuous predictions matches or outperforms Deterministic Information Bottleneck (`DIB`) encoders at sub-7-bit budgets across $K \le 256$ in India ($\Delta R^2 = +0.0157$ to $+0.0193$) and at $K=32, 64$ in the U.S. before finite-sample overfitting above $K=128$.

## Repository Contents

- **Analysis & Figure Scripts:** `run_all.py`, `stage1_prepare_microdata.py`, `stage2_analyze.py`, `stage2_figures.py`, `stage2_cross_country.py`, `stage2_cross_country_figures.py`, `stage2_phase2_stress_tests.py`, `phase1_audit_experiments.py`
- **`results/`:** Strictly aggregate population-weighted summary CSVs, JSONs, $K=10$ archetype codebooks (`stage2/archetypes_summary.csv`, `cross_country/us2024_archetypes_summary.csv`), and `reproduction_report.md` (zero respondent-level records)
- **`requirements.txt`:** Exact pinned Python package versions
- **`DATA_TERMS_COMPLIANCE.md` & `CITATION.cff`:** Agency source terms and citation metadata

## Licensing

- **Source Code:** Licensed under the **MIT License** (see [`LICENSE`](LICENSE)).
- **Aggregate Outputs:** Exported aggregate summary tables, JSON metrics, and archetype codebooks in `results/` are released under **CC BY 4.0**.
- **Excluded Survey Microdata:** Raw and respondent-level processed microdata are **NOT** included in this repository and remain governed by their original statistical agency terms:
  - **India TUS 2024 (NSS Schedule 10.6):** MoSPI Catalog `DDI-IND-NSO-TUS-2024-24` (`https://microdata.gov.in/`)
  - **U.S. ATUS 2024 & Pooled 2003–2025:** U.S. Bureau of Labor Statistics (`https://www.bls.gov/tus/`)
  - **IPUMS MTUS v1.5:** IPUMS (`https://doi.org/10.18128/D062.V1.5`; bibliography registration required at `https://bibliography.ipums.org/`)

## Reproducing Locally from Official Microdata

1. Install dependencies in Python `3.15+`:
   ```bash
   pip install -r requirements.txt
   ```
2. Independently obtain the raw survey files from MoSPI, BLS, and IPUMS MTUS under their respective terms of use and place them in your local working directory (`data/raw/india_tus2024/`, `data/raw/atus_2024/`, `data/raw/atus_2003_2025/`, `data/raw/mtus_v1_5/`).
3. Run the end-to-end pipeline and audit suite with deterministic seeding, pointing `--data-dir <PATH>` to your local data directory:
   ```bash
   PYTHONHASHSEED=2026 python3 -u run_all.py --verify-only
   PYTHONHASHSEED=2026 python3 -u phase1_audit_experiments.py --data-dir <PATH>
   ```
