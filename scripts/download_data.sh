#!/usr/bin/env bash
# Downloads the raw public datasets VisaLens is built from into data/raw/.
# Re-running is safe: files that already exist are skipped.
# Usage: bash scripts/download_data.sh
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RAW="$ROOT/data/raw"
UA="Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Safari/605.1.15"
FAILED=()

fetch() {  # fetch <url> <dest>
  local url="$1" dest="$2"
  if [[ -s "$dest" ]]; then echo "skip  $(basename "$dest")"; return; fi
  mkdir -p "$(dirname "$dest")"
  echo "get   $(basename "$dest")"
  if ! curl -fL --retry 3 --retry-delay 5 -A "$UA" -o "$dest.part" "$url"; then
    rm -f "$dest.part"; FAILED+=("$url"); return
  fi
  mv "$dest.part" "$dest"
}


# USCIS H-1B Employer Data Hub (Tableau crosstab export, one file per fiscal year).
HUB="https://bigdataanalyticspub-sb.uscis.dhs.gov/views/H1BEmployerDataHub-Final/H1BPublic.csv"
for fy in $(seq 2014 2026); do
  fetch "$HUB?Fiscal%20Year%20%20%20=$fy" "$RAW/uscis_hub/h1b_hub_fy$fy.csv"
done

# DOL OFLC LCA and PERM files reject command-line downloads (HTTP 403), so they are
# downloaded in a web browser instead: open scripts/dol_downloads.html, click
# "Download all", then run `python scripts/import_dol_downloads.py` to verify the files
# and move them into data/raw/.

# NCES CIP 2020 -> SOC 2018 crosswalk.
fetch "https://nces.ed.gov/ipeds/cipcode/Files/CIP2020_SOC2018_Crosswalk.xlsx" "$RAW/crosswalk/CIP2020_SOC2018_Crosswalk.xlsx"

# BLS SOC 2010 -> SOC 2018 crosswalk (DOL files switched code versions in FY2021-FY2023).
fetch "https://www.bls.gov/soc/2018/soc_2010_to_2018_crosswalk.xlsx" "$RAW/crosswalk/soc_2010_to_2018_crosswalk.xlsx"

# O*NET 31.0 (CC BY 4.0).
ONET="https://www.onetcenter.org/dl_files/database/db_31_0_csv"
# O*NET 31.0 renamed "Alternate Titles" to job_titles.csv.
for f in occupation_data sample_of_reported_titles job_titles; do
  fetch "$ONET/$f.csv" "$RAW/onet/$f.csv"
done

# ICE SEVP "SEVIS by the Numbers" 2024: OPT/STEM OPT/CPT employer and national tables, STEM list.
BTN="https://www.ice.gov/doclib/sevis/btn/2024"
fetch "$BTN/2024_Top200_Employers_OPT_STEM_OPT_Students.pdf" "$RAW/sevp/2024_Top200_Employers_OPT_STEM_OPT_Students.pdf"
fetch "$BTN/2024_Top200_EmployersCPT_Students.pdf"           "$RAW/sevp/2024_Top200_EmployersCPT_Students.pdf"
fetch "$BTN/2024_TotalNumberSevisRecordsWithAuthorizationsParticipate_OPT_CPT_STEM_OPT.pdf" "$RAW/sevp/2024_TotalNumberSevisRecords_OPT_CPT_STEM_OPT.pdf"
fetch "$BTN/TotalNumberAnnualOPT_STEM_OPT_CPT_AuthorizationsWithEmpStartDatesDuringIndicatedCY2007_2024.pdf" "$RAW/sevp/AnnualOPT_STEM_OPT_CPT_2007_2024.pdf"
fetch "$BTN/2024_Top100_PrimaryMajorsNumberActiveSevisRecords.pdf" "$RAW/sevp/2024_Top100_PrimaryMajors.pdf"
fetch "https://www.ice.gov/doclib/sevis/pdf/stemList2024.pdf" "$RAW/sevp/stemList2024.pdf"

echo
du -sh "$RAW"/* 2>/dev/null
if (( ${#FAILED[@]} )); then
  echo "FAILED downloads:"; printf '  %s\n' "${FAILED[@]}"; exit 1
fi
echo "All downloads complete."
