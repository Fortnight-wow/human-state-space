# Data Governance, Licensing, and Terms-of-Use Compliance

This repository contains **only reproducible analysis code and strictly aggregate, non-identifying summary tables and codebooks**. **Zero respondent-level microdata** from any survey are stored, redistributed, or tracked in version control.

## 1. Source Microdata Terms & Official Access Portals

1. **India Time Use Survey (TUS) 2024 — MoSPI NSS Schedule 10.6:**
   - **Source:** Ministry of Statistics and Programme Implementation (MoSPI), Government of India (`https://microdata.gov.in/` / Catalog `DDI-IND-NSO-TUS-2024-24`).
   - **Compliance:** Raw (`tus106HH.csv`, `tus106PER.csv`) and harmonized respondent-level files were kept strictly on the local workstation and are excluded from version control and public release bundles. No respondent re-identification is attempted.
2. **U.S. American Time Use Survey (ATUS) 2024 & Pooled 2003–2025:**
   - **Source:** U.S. Bureau of Labor Statistics (BLS) public-use microdata (`https://www.bls.gov/tus/`).
   - **Compliance:** Users reproducing Stage 1–2 locally must obtain raw `.dat` files directly from BLS under standard BLS public-use citation terms.
3. **IPUMS Multinational Time Use Study (MTUS) Version 1.5:**
   - **Source:** IPUMS MTUS Extract System (`https://www.mtusdata.org/`), DOI: `https://doi.org/10.18128/D062.V1.5`.
   - **Prohibition on Redistribution:** Per IPUMS MTUS license conditions, raw IPUMS MTUS extracts (`mtus_00001.dat`, `mtus_00001.xml`), syntax files, and person/diary-level harmonized tables are **NOT redistributed**, **NOT committed to Git**, and have been excluded from all public artifacts.
   - **Mandatory Citation:**
     > Kimberly Fisher, Jonathan Gershuny, Sarah M. Flood, Juana Lamote, Liana C. Sayer, Daniel Backman, Etienne Breton, and Stephanie Richards. *Multinational Time Use Study Extract System: Version 1.5* [dataset]. Minneapolis, MN: IPUMS, 2025. https://doi.org/10.18128/D062.V1.5
   - **Original Sample Providers Cited:** Argentina INDEC (*ENUT 2021*), Statistics Canada (*GSS Cycle 24, 2010*), Statistics South Africa (*Time Use Survey 2010*), and U.S. BLS (*ATUS 2024*).
   - **IPUMS Bibliography Mandate:** The full title and citation of any publication, report, or educational material using MTUS v1.5 must be submitted to `https://bibliography.ipums.org/`.
