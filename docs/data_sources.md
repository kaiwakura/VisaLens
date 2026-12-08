# Data sources

Every number VisaLens displays comes from one of the public datasets below. Nothing is
entered by hand. This page records what each dataset contains, the years used, the
columns the pipeline relies on, its limitations, and its terms of use.

All sources were verified by downloading and parsing the files in December 2026.

## Summary

| Dataset | Publisher | Years used | Level | Update frequency | Used for |
|---|---|---|---|---|---|
| H-1B Employer Data Hub | USCIS (DHS) | FY2014–FY2026 | Employer × location × year | Quarterly (with lag) | Petition statistics, model labels and features |
| LCA disclosure data | DOL Office of Foreign Labor Certification | FY2014–FY2026 | One row per LCA case | Annual to FY2019, quarterly since | Occupations, job titles, wages, worksites |
| PERM disclosure data | DOL OFLC | FY2014–FY2026 | One row per PERM case | Quarterly / annual | Green card (labor certification) statistics |
| CIP 2020 → SOC 2018 crosswalk | NCES (Dept. of Education) with BLS | 2020 edition | Program → occupation | Per CIP revision (~10 years) | Major filter |
| O*NET 31.0 database | DOL / National Center for O*NET Development | 31.0 | Occupation | Several releases per year | Job title standardization |
| SEVIS by the Numbers 2024 | ICE Student and Exchange Visitor Program | Calendar 2024 (national series 2007–2024) | Top-200 employers; national | Annual | OPT, STEM OPT and CPT information |
| STEM Designated Degree Program List | DHS / ICE SEVP | July 2024 | CIP code | Occasional | STEM OPT eligibility of a major |

## USCIS H-1B Employer Data Hub

- **Where:** <https://www.uscis.gov/tools/reports-and-studies/h-1b-employer-data-hub>.
  The static CSV files on the archived "Data Hub Files" page stop at FY2023. FY2024 onward
  is only offered through the hub's Tableau "Crosstab View" download, so
  `scripts/download_data.sh` uses that export (`H1BPublic.csv`, filtered by fiscal year)
  for every year. This keeps one consistent format for FY2014–FY2026.
- **Format:** long CSV, one row per (employer-location row, measure). The pipeline pivots
  it to one row per employer-location-year.
- **Columns used:** `Employer (Petitioner) Name`, `Fiscal Year`, `Industry (NAICS) Code`
  (2-digit sector), `Petitioner City/State/Zip Code`, `Tax ID` (last 4 digits only),
  `Line by line` (row id), `Measure Names`, `Measure Values`.
- **Measures:** approvals and denials for six I-129 categories: New Employment,
  New Concurrent, Change of Employer, Continuation, Change with Same Employer, Amended.
  VisaLens groups the first three as **initial** employment and the last three as
  **continuing** employment, matching the families USCIS historically published.
- **Semantics:** counts are *workers* (beneficiaries) on petitions whose *first decision*
  fell in that fiscal year. Appeals, revocations and pending petitions are excluded.
- **Validation performed:** 13 files, 610k–790k long rows each; same 10-column header in
  every file; each file contains only its own fiscal year; 12 known measure names; files
  end with complete rows. "Data as of 9/30/2026" is shown in the hub for FY2026.
- **Limitations:** employer names are free text with spelling variants; the tax ID is
  truncated to 4 digits and contains typos; addresses are mailing addresses, not
  worksites; counts are not distinct people; fiscal year is decision year, not filing year.
- **Terms:** U.S. government work, public domain.

## DOL OFLC LCA disclosure data (H-1B, H-1B1, E-3)

- **Where:** <https://www.dol.gov/agencies/eta/foreign-labor/performance> →
  "Disclosure Data". FY2020+: `LCA_Disclosure_Data_FY{year}_Q{1-4}.xlsx`. FY2014–FY2019:
  one annual file per year (`H-1B_FY14_Q4.xlsx`, `H-1B_Disclosure_Data_FY15_Q4.xlsx`,
  `..._FY16.xlsx`, `..._FY17.xlsx`, `..._FY2018_EOY.xlsx`, `..._FY2019.xlsx`). The exact
  list with official sizes is `scripts/dol_manifest.csv`.
- **Quarterly files are not cumulative.** DOL's page describes disclosure data as
  cumulative for the fiscal year, but the FY2020+ LCA files are not: for example FY2021
  Q3 is 290 MB and Q4 is 97 MB (sizes checked 2026-12-05). After loading all 28 files,
  25 hold only their own quarter's decisions; FY2021 Q2, FY2021 Q3 and FY2023 Q2 also
  repeat some earlier-quarter decisions. All four quarters are needed, and the pipeline
  de-duplicates by case number (keeping the latest decision), so overlap is harmless.
- **Layouts:** the current ETA-9035 layout started in FY2020. Older files use different
  column names, which `ingest_lca.py` maps through an alias table. They have no
  employer FEIN, and the employment-type breakdown (new employment, change of employer,
  ...) appears only from FY2017; earlier values are kept as missing, not zero.
- **Columns used:** `CASE_NUMBER`, `CASE_STATUS`, `DECISION_DATE`, `VISA_CLASS`,
  `JOB_TITLE`, `SOC_CODE`, `SOC_TITLE`, `TOTAL_WORKER_POSITIONS`, the six employment-type
  counts, `EMPLOYER_NAME`, `EMPLOYER_STATE`, `EMPLOYER_FEIN`, `NAICS_CODE`,
  `WORKSITE_STATE`, `WAGE_RATE_OF_PAY_FROM`, `WAGE_UNIT_OF_PAY`, `PREVAILING_WAGE`,
  `PW_WAGE_LEVEL`, `H-1B_DEPENDENT`.
- **Occupation codes:** DOL moved from SOC 2010 to SOC 2018 codes during FY2021–FY2023
  (for example 15-1132 → 15-1252 Software Developers). Older codes are mapped with the BLS
  2010→2018 crosswalk (below) before features and app tables are built.
- **Loaded build (2026-12-06):** 7,467,831 cases after de-duplication, 494k–662k per
  year, 97.7% H-1B. 97.3% of H-1B cases link to a USCIS employer (exact name 96.6%, 34-character
  cut name 0.3%, exact name with another tax-ID suffix 0.3%, fuzzy 0.1%).
- **Limitations:** an LCA is not a petition; many certified LCAs are never used; one LCA
  can cover several positions; wages are offered wages at the first worksite.
- **Access note:** dol.gov rejects scripted downloads (HTTP 403), so these files are
  downloaded in a browser via `scripts/dol_downloads.html` and moved into place with
  `scripts/import_dol_downloads.py`, which checks each file against DOL's size.
  Optionally, `scripts/compact_dol_files.py` rewrites the 4.7 GB of workbooks as 0.6 GB
  of gzipped CSVs holding only the columns VisaLens uses; ingestion prefers those copies.
- **Terms:** public domain. Files exclude personal information about workers.

## DOL OFLC PERM disclosure data

- **Files:** one per fiscal year, FY2014–FY2026 (FY2024 has two, one per form version).
  Names vary by year (`PERM_FY14_Q4.xlsx`, `PERM_Disclosure_Data_FY2018_EOY.xlsx`,
  `PERM_FY2019.xlsx`, ...); see `scripts/dol_manifest.csv`.
- **Two layouts:** DOL redesigned Form ETA-9089 in FY2024. The pipeline maps both layouts
  to one schema (`src/visalens/data/ingest_perm.py`). The new layout has no foreign
  worker field of study or current visa class, so those fields exist only for FY2014–FY2024.
- **Loaded build (2026-12-06):** 1,458,924 cases; 70–87% link per year (79.6% overall) to a USCIS H-1B employer
  (lower in recent years, when more PERM filers have never filed an H-1B).
- **Limitations:** PERM certification is step one of a green card case (followed by I-140
  and I-485/consular processing). VisaLens never calls it a green card approval.

## NCES CIP 2020 → SOC 2018 crosswalk

- **Where:** <https://nces.ed.gov/ipeds/cipcode/resources.aspx?y=56>, file
  `CIP2020_SOC2018_Crosswalk.xlsx`, sheet `CIP-SOC`.
- **Columns:** `CIP2020Code`, `CIP2020Title`, `SOC2018Code`, `SOC2018Title`. Codes are
  re-formatted (Excel stores `01.0000` as `1.0`). "NO MATCH" rows are dropped.
- **Limitation:** describes what programs prepare students for, not what employers hire.

## BLS SOC 2010 → SOC 2018 crosswalk

- **Where:** <https://www.bls.gov/soc/2018/crosswalks.htm>, file
  `soc_2010_to_2018_crosswalk.xlsx`, saved to `data/raw/crosswalk/`.
- **Use:** `src/visalens/data/soc.py` maps pre-2018 SOC codes in LCA and PERM records to
  2018 codes for the app's occupation tables and major filters. When one 2010 code splits
  into several 2018 codes, it goes to the 2018 code with the most filings in FY2023+.
- **Status:** loaded in the 2026-12-06 build. bls.gov blocks scripted downloads, so if
  `download_data.sh` fails, download the file in a browser and save it to
  `data/raw/crosswalk/`. Without it the app says so above the occupation table.

## O*NET 31.0

- **Where:** <https://www.onetcenter.org/database.html>. Files `occupation_data.csv`,
  `sample_of_reported_titles.csv`, and `job_titles.csv` (named `alternate_titles` before
  release 31.0).
- **Terms:** Creative Commons Attribution 4.0. Attribution: "This product includes
  information from O*NET 31.0 Database by the U.S. Department of Labor, Employment and
  Training Administration (USDOL/ETA). Used under the CC BY 4.0 license."

## ICE SEVP: SEVIS by the Numbers and top-200 employer lists

- **Where:** <https://www.ice.gov/sevis/whats-new> and the yearly SEVIS by the Numbers
  pages.
- **Files:** Top 200 Employers for OPT and STEM OPT Students and Top 200 Employers for CPT
  Students for calendar 2017, 2018, 2019 and 2024; a cumulative 2003–2019 list of top
  pre- and post-completion OPT employers (rank only, no yearly counts); annual national
  OPT/STEM OPT/CPT authorizations 2007–2024; DHS STEM Designated Degree Program List
  (2024). ICE published no employer lists for 2020–2023. The PDFs are stored in
  `data/raw/sevp/` and parsed by `visalens.data.ingest_reference`.
- **Recent vs historical:** the app labels 2024 lists as recent and 2017–2019 (and the
  cumulative list) as historical, and always shows the list years.
- **What exists:** employer-level OPT/CPT counts are published *only* for the top 200
  employers per program, under brand-level names (e.g. "Amazon"). Everything else is
  national or school-level. VisaLens shows employer figures only for matched top-200
  employers and labels national totals as national.
- **What does not exist publicly:** employer-level OPT/CPT data beyond the top 200, any
  hiring denominators, and intern-to-full-time conversion data.

## Metrics that the data cannot support

| Requested metric | Status | Reason |
|---|---|---|
| Share of a company's new hires who receive sponsorship | **Unavailable** | No public source reports total new hires by employer |
| Hiring rate by academic major | **Unavailable** | No public source links hires to majors (old PERM forms list sponsored workers' fields of study only) |
| Employer-level OPT/CPT outside ICE's top 200 | **Unavailable** | Not published |
| Occupation-specific H-1B *approval* rates | **Unavailable** | USCIS publishes approvals by employer only; occupation detail comes from LCAs, which are not approvals |
| Sponsorship intensity | **Proxy only** | Uses the self-reported employee count on PERM forms when present |
