# Roadmap

The MVP covers what public data can support reliably. Items below are ordered by how
soon they could be built with *existing* reliable data versus what needs new data.

## Near term (existing public data)

- **Occupation-level forecasts.** Predict whether an employer files LCAs in a given SOC
  occupation group next year (LCA data, FY2014+; needs the SOC 2010→2018 crosswalk). The employer-level pipeline already
  computes per-occupation yearly counts, so this is mostly a new label and evaluation.
- **Filing volume regression.** Forecast the number of initial-employment workers next
  year (e.g. Poisson/Tweedie gradient boosting). See `notebooks/05_volume_regression.ipynb`
  for the initial investigation.
- **Measure entity-matching quality.** Hand-label a stratified sample of merged and
  unmerged name pairs and report precision and recall of the clustering and DOL linking.
- **Company comparison view.** Side-by-side history and forecasts for 2–4 employers.
- **Parent-company grouping.** An optional, *curated and documented* mapping from legal
  entities to parent companies (e.g. the Amazon entities), shown as an explicit "combine"
  option rather than an automatic merge.
- **Automated refresh.** A scheduled GitHub Action that checks the DOL and USCIS pages
  for new quarterly files, reruns `make pipeline`, and opens a pull request with the new
  database and a metrics diff. (DOL blocks scripted downloads today, so this needs a
  documented manual step or an official bulk API.)
- **Drift monitoring.** Track base rates and calibration each new fiscal year; retrain
  when calibration error exceeds a threshold. FY2026 (the $100,000 fee proclamation year)
  is the first natural test.

## Requires new data sources

- **Internship-to-full-time conversion rates** (priority). No public dataset links
  internships to later full-time employment by employer. Options: university career
  center outcome surveys (aggregate, school-level), voluntary student reports, or
  partnerships with schools. Any such feature must state its sample size and
  self-selection bias.
- **International student internship conversion and return-offer rates.** Same gap; would
  rely on crowdsourced or school-reported data.
- **Hiring percentages by major and job title.** Needs hiring denominators that public
  government data does not have.
- **Crowdsourced outcomes / student-reported sponsorship experiences.** Needs moderation,
  identity/abuse controls and clear labelling separate from official data.

## Product features (later)

- Personalized employer recommendations ranked by relevant occupation history.
- Resume and job description matching.
- NLP detection of "no sponsorship" language in job postings.
- Additional categories (O-1, L-1, TN) where USCIS publishes employer-level data.
