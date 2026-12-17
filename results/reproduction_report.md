# Phase 1 Exact Reproduction & Integrity Audit Report (`as-is` Baseline)

## 1. Bit-for-Bit Codebase Rebuild Verification (`git diff results/`)
- **Stage 1 (`stage1_prepare_microdata.py`) + Stage 2 India (`stage2_analyze.py`) + Stage 2 Cross-Country (`stage2_cross_country.py`) + Figures (`stage2_figures.py`, `stage2_cross_country_figures.py`)** were re-executed end-to-end from `data/raw/`.
- `git diff results/` returned **0 differences** across all 25 CSV and JSON outputs in `results/stage2/` and `results/cross_country/`.

## 2. Manuscript (`manuscript.pdf` / `manuscript.tex`) vs. Rebuilt Pipeline Comparison

Any discrepancy $> 10^{-4}$ beyond printed rounding precision is flagged with **[FLAG > 1e-4]**.

| Location | Metric | Manuscript Printed | Rebuilt Exact | Abs Diff | Status |
| :--- | :--- | ---: | ---: | ---: | :--- |
| Abstract / Table 1 | India TUS 2024 analytic n | 450457 | 450457.000000 | 0.000000 | MATCH (Exact) |
| Abstract / Sec 3.1 | India TUS 2024 FSUs | 9969 | 9969.000000 | 0.000000 | MATCH (Exact) |
| Sec 3.1 | India TUS 2024 HHs | 139483 | 139483.000000 | 0.000000 | MATCH (Exact (see HH reconciliation below)) |
| Sec 3.1 | India Kish N_eff | 348777.9 | 348777.864787 | 0.035213 | MATCH (1-dec round) |
| Sec 3.1 | India train n / test n | 360038 | 360038.000000 | 0.000000 | MATCH (Exact) |
| Table 2 | India R0 H_max (bits) | 74.984 | 74.984219 | 0.000219 | MATCH (3-dec round) |
| Table 2 | India R1 valid / total | 0.006033664079641091 | 0.003138 | 0.002896 | **[FLAG > 1e-4]** FLAG >1e-4: Printed denom 122,148 stale vs actual 234,900 |
| Table 2 | India R1 survival ratio | 0.00314 | 0.003138 | 0.000002 | MATCH (Consistent with 737/234,900, inconsistent with 737/122,148) |
| Table 2 | India R1 Delta (bits) | -8.316 | -8.316166 | 0.000166 | **[FLAG > 1e-4]** FLAG >1e-4 vs -log2(737/122,148)=-7.3728 (diff=0.9434 bits) |
| Table 2 | India Joint R1..R5 H_feas | 63.595 | 63.594833 | 0.000167 | MATCH (3-dec round) |
| Table 2 | India Joint R1..R5 Delta | -11.389 | -11.389385 | 0.000385 | MATCH (3-dec round) |
| Table 2 | US U0 H_max (bits) | 49.752 | 49.752047 | 0.000047 | MATCH (3-dec round) |
| Table 2 | US Joint U1..U4 H_feas | 44.498 | 44.498312 | 0.000312 | MATCH (3-dec round) |
| Table 2 | US Joint U1..U4 Delta | -5.254 | -5.253735 | 0.000265 | MATCH (3-dec round) |
| Table 3 | India Indep Marginals | 49.472 | 49.471700 | 0.000300 | MATCH (3-dec round) |
| Table 3 | India Chow-Liu CE | 36.462 | 36.462416 | 0.000416 | MATCH (3-dec round) |
| Table 3 | India AR-MLP CE | 34.099 | 34.099407 | 0.000407 | MATCH (3-dec round) |
| Table 3 | India AR-Logit CE | 34.052 | 34.051891 | 0.000109 | MATCH (3-dec round) |
| Table 3 | India Plug-in H_emp | 18.537 | 18.536570 | 0.000430 | MATCH (3-dec round) |
| Table 3 | India Full-X R^2 | 0.6541 | 0.654050 | 0.000050 | MATCH (4-dec round) |
| Table 3 | India Full-X Acc (%) | 60.53 | 60.528048 | 0.001952 | MATCH (2-dec round) |
| Table 3 | India DIB Near-Sat H_T / R2 | 4.675 | 4.674788 | 0.000212 | MATCH (3-dec round) |
| Table 3 | India DIB Near-Sat R2 | 0.657 | 0.656549 | 0.000451 | MATCH (3-dec round) |
| Table 3 | India DIB Peak H_T | 6.181 | 6.181457 | 0.000457 | MATCH (3-dec round) |
| Table 3 | India DIB Peak R2 | 0.665 | 0.665119 | 0.000119 | MATCH (3-dec round) |
| Table 3 | US Indep Marginals | 36.143 | 36.142529 | 0.000471 | MATCH (3-dec round) |
| Table 3 | US Chow-Liu CE | 26.965 | 26.964854 | 0.000146 | MATCH (3-dec round) |
| Table 3 | US AR-MLP CE | 28.232 | 28.231619 | 0.000381 | MATCH (3-dec round) |
| Table 3 | US AR-Logit CE | 26.031 | 26.031358 | 0.000358 | MATCH (3-dec round) |
| Table 3 | US Plug-in H_emp | 12.437 | 12.437206 | 0.000206 | MATCH (3-dec round) |
| Table 3 | US Full-X R^2 | 0.3128 | 0.312764 | 0.000036 | MATCH (4-dec round) |
| Table 3 | US Full-X Acc (%) | 38.59 | 38.589776 | 0.000224 | MATCH (2-dec round) |
| Table 3 | US DIB Near-Sat H_T | 2.901 | 2.900875 | 0.000125 | MATCH (3-dec round) |
| Table 3 | US DIB Near-Sat R2 | 0.286 | 0.286386 | 0.000386 | MATCH (3-dec round) |
| Table 3 | US DIB Peak H_T | 5.552 | 5.551793 | 0.000207 | MATCH (3-dec round) |
| Table 3 | US DIB Peak R2 | 0.294 | 0.294448 | 0.000448 | MATCH (3-dec round) |
| Table 4 | India Refined H_CL | 36.37 | 36.373654 | 0.003654 | MATCH (2-dec round) |
| Table 4 | US Refined H_CL | 28.92 | 28.918993 | 0.001007 | MATCH (2-dec round) |
| Sec 4.3 | IN-US Matched AR-Logit IN | 8.08 | 8.083704 | 0.003704 | MATCH (2-dec round) |
| Sec 4.3 | IN-US Matched AR-Logit US | 8.2 | 8.200645 | 0.000645 | MATCH (2-dec round) |
| Sec 4.3 | Transfer IN->US R2 | 0.127 | 0.126972 | 0.000028 | MATCH (3-dec round) |
| Sec 4.3 | Transfer US->IN R2 | 0.254 | 0.254209 | 0.000209 | MATCH (3-dec round) |
| Table 5 | MTUS AR2021 H_CL / AR | 11.22 | 11.219916 | 0.000084 | MATCH (2-dec round) |
| Table 5 | MTUS CA2010 AR-Logit | 9.35 | 9.352294 | 0.002294 | MATCH (2-dec round) |
| Table 5 | MTUS US2024 AR-Logit | 9.49 | 9.491180 | 0.001180 | MATCH (2-dec round) |
| Table 5 | MTUS ZA2010 AR-Logit | 11.03 | 11.031059 | 0.001059 | MATCH (2-dec round) |
| Sec 4.3 | 5-Country CA2010->US2024 R2 | 0.21 | 0.210462 | 0.000462 | MATCH (3-dec round) |
| Sec 4.3 | 5-Country IN2024->CA2010 R2 | -0.084 | -0.084131 | 0.000131 | MATCH (3-dec round) |
| Sec 4.4 | ATUS 2019 -> 2020 -> 2021 DIB R2 (2020) | 0.271 | 0.271499 | 0.000499 | MATCH (3-dec round) |
| Sec 4.4 | ATUS 2020 mean leisure min | 299.5 | 299.468090 | 0.031910 | MATCH (1-dec round) |

## 3. India TUS 2024 Household Count Reconciliation (`139,489` vs `139,487` vs `139,483`)

- **Raw HH file (`tus106HH.csv`):** `139,489` rows, `139,489` unique `(FSU_Serial_No, Sample_HH_No)` keys (`0` duplicates, `0` non-positive `MULT`).
- **`Survey_Code` breakdown in `tus106HH.csv`:**
  - `Survey_Code == '1'` (original HH surveyed): `130,916`
  - `Survey_Code == '2'` (substituted HH surveyed): `8,571`
  - Subtotal surveyed HHs matching **MoSPI headline report**: `130,916 + 8,571 = 139,487`
  - `Survey_Code == '3'` (casualty / not surveyed, blank `Response_Code`, 0 rows in `tus106PER.csv`): `2`
- **Person file (`tus106PER.csv`):** `10,211,478` episode rows covering `533,719` all-age members (`454,192` aged 6+) across the `139,487` surveyed HHs.
- **Stage 1 Analytic Sample (`india_tus2024_harmonized.csv.gz`):** Requiring age `>= 6` and at least one primary/major episode (`Major_Activity_Flag == '1'`) excludes `3,735` age-6+ individuals lacking a valid `Major_Activity_Flag == '1'` diary and `4` HHs where no age-6+ member had a valid `Major_Activity_Flag == '1'` episode, leaving **`450,457` respondents across `139,483` households and `9,969` FSUs** (`0` unmerged records).

## 4. `R1_Geo_Hierarchy` & Table 2 Math Audit

- **Identified Bug in `stage2_cross_country.py` line 402 & `manuscript.tex` Table 2:**
  - Actual observed cardinalities: `x_state_code = 36`, `x_nss_region_code = 87`, `x_district_code = 75`.
  - True Cartesian geo product: `36 * 87 * 75 = 234,900`; observed valid `(state, nss_region, district)` triplets: `737`.
  - Exact math: `737 / 234,900 = 0.0031375053`, `log2(737 / 234,900) = -8.31616638 bits`.
  - Cause of inconsistency: `stage2_cross_country.py` line 402 computed ratios using `234,900` correctly, **but hardcoded a stale description string `737 valid triplets vs 122,148`** (`36 * 87 * 39 = 122,148` gave `737 / 122,148 = 0.006034`, `log2 = -7.3728`, discrepancy `0.9434 bits`).
- **Secondary CSV audit finding:** `feasibility_audit.csv` wrote `H_after_rule_bits = 0.0` as a placeholder on individual rules `R2..R5` and `U1..U4` (only computing joint `H_after_rule_bits` on `ALL_Operationalized`); fixed to store marginal post-rule `H_max - bits_removed`.

## 5. Leakage & Split-Discipline Audit Findings (Pre-Fix)

1. **Zero Cluster / HH Split Crossings Verified:** Programmatic checks confirm `0` shared FSUs (`7,978` train / `1,991` test) and `0` shared HHs (`111,623` train / `27,860` test) in India TUS 2024, `0` shared respondents (`TUCASEID`) in ATUS 2024 (`6,135` train / `1,534` test), and `0` shared `cluster_id` (`HLDID` / `IDENT`) in all 4 MTUS splits (`AR2021`, `CA2010`, `US2024`, `ZA2010`).
2. **[LEAKAGE FIXED IN PHASE 1] Pooled ATUS 2003–2025 K-Means (`Module F`, `stage2_cross_country.py` lines 1096–1106):** `km_03` (`K=10` Hellinger archetypes) and `cents_glob` were fit on `H_all` (all `258,954` train + test rows across 2003–2025) before splitting each year! Fixed to fit strictly on pooled training indices across 2003–2025.
3. **[LEAKAGE FIXED IN PHASE 1] Test-Set Category Peeking (`integerize_dataframe` & MTUS/0325 global dicts):** `stage2_analyze.py` line 315 took `sorted(set(X_train[c]).union(set(X_test[c])))`, and `stage2_cross_country.py` lines 820/903/1016/1108 inspected full train+test categories. Fixed to construct category maps strictly from training data (`__UNK__` reserved for unseen test categories).
4. **[LEAKAGE FIXED IN PHASE 1] Post-Hoc Test DIB Peak/Near-Sat Selection (`stage2_cross_country.py` lines 797–798, 947; Table 3 DIB points):** Selecting peak / `<=6.2b` DIB operating points via `max(dib, key=lambda r: r['alloc_R2'])` inspected held-out test `R^2`. Fixed to select DIB operating `beta` via an inner cluster-stratified train/validation split inside train.
5. **[HYGIENE FIXED IN PHASE 1] Per-Encoding Chow–Liu `alpha` Tuning & Explicit Seeds:** `stage2_analyze.py` line 1201 and `stage2_cross_country.py` line 613 reused `Baseline`'s `best_alpha` on `Coarsened`/`Refined` instead of tuning inside each encoding's train CV, and `LogisticRegression` (`AR-Logit`) lacked `random_state=SEED`.
