# Freddie Mac development data (local only)

Source: [Freddie Mac Single-Family Loan-Level Dataset](https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset). The current access route is the [Clarity SFLLD Data Download page](https://claritydownload.fmapps.freddiemac.com/). Register, sign in, and accept the applicable terms there. The proposed development release is **Release 47 (July 2026)**, with performance through **March 31, 2026**. Check the release label at download time and retain the exact release in the inventory.

Download only the **Standard Dataset sample** archives `sample_2006.zip`, `sample_2015.zip`, and `sample_2022.zip` into `data/freddie/raw/`. Keep the original archive names and leave them compressed. If Clarity presents different names or a newer release, record what it offers and review the selection before substituting. These three annual samples should contain up to 50,000 sampled loans per year, with paired origination and monthly performance text files. They are a development subset, not a population sample for final portfolio rates.

Local layout:

```text
data/freddie/
  README.md             tracked instructions only
  raw/                  untouched downloaded ZIP files
  extracted/            local decompressed pipe-delimited files
  interim/              local typed staging data
  processed/            local Parquet data
```

The four data directories are Git-ignored. Do not add archives, extracted records, derived loan-level data, credentials, browser cookies, or access tokens to Git, reports, CI artifacts, or public demo images. Freddie Mac's [dataset terms](https://capitalmarkets.freddiemac.com/crt/docs/pdfs/fre_terms_conditions_sflld.pdf) govern use and distribution. Noncommercial research results have a limited publication allowance; the underlying data and reconstructible derived data remain restricted.

After the ZIPs are placed in `raw/`, continue the feasibility workflow: record names, sizes and SHA-256 hashes; inspect ZIP member names and decompressed sizes; validate Release 47 positional layout and pipe counts against the [July 2026 guide](https://www.freddiemac.com/fmac-resources/research/pdf/general_user_guide_july_2026.pdf) and file layout; profile key uniqueness, missingness and sentinels, categorical cardinalities, and date coverage; verify the origination/performance join; then update `reports/freddie/data_inventory.json`, `reports/freddie/data_inventory.md`, and `FREDDIE_DATA_FEASIBILITY.md`. Do not fit models in this phase.
