# Data provenance

Primary source: U.S. Census Bureau, 2024 ACS 1-Year Public Use Microdata Sample (PUMS), national person CSV ZIP.

- Official file: `csv_pus.zip`
- Official URL: https://www2.census.gov/programs-surveys/acs/data/pums/2024/1-Year/csv_pus.zip
- Official directory: https://www2.census.gov/programs-surveys/acs/data/pums/2024/1-Year/
- 2024 PUMS User Guide: https://www2.census.gov/programs-surveys/acs/tech_docs/pums/2024ACS_PUMS_User_Guide.pdf
- 2024 PUMS Data Dictionary: https://www2.census.gov/programs-surveys/acs/tech_docs/pums/data_dict/PUMS_Data_Dictionary_2024.pdf

The Census directory exposes the file and size but does not publish a SHA-256 checksum beside it. `00_download_data.py` therefore records the locally observed SHA-256, byte size, HTTP provenance, ZIP member list and CRC integrity result. If a publisher checksum is supplied later, place it in `source.expected_sha256` in `config.yaml` and the download will fail on mismatch.

## Income adjustment

The ACS PUMS User Guide states that ADJINC is divided by 1,000,000 and multiplied by income variables including PINCP to express values in 2024 dollars. The pipeline applies this before income subgroup thresholds are calculated and before synthesis.
