# Obtaining local inputs

The original project includes `delhi_aqi.csv` locally. It is intentionally ignored by Git until its provenance and redistribution terms are verified. No verified public download URL was supplied, so one is not invented.

To reproduce the checked baseline, request the original approved dataset from the project owner and place it at `data/raw/delhi_aqi.csv`. Compare its SHA-256 with `reports/baseline_reference/metrics.json`. A different file produces a different experiment.

Required columns: `date` containing ISO-format timestamps and `pm2_5` containing finite, nonnegative numeric values. The CSV also contains other pollutant columns, but the reference baseline uses only these two. Units and timezone must be confirmed before interpreting magnitudes.

NetCDF inputs remain at `data/raw/imd/`. They are not used by the baseline. Refer to `data/README.md` for outstanding provenance work.
