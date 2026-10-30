# Repository preparation verification

Verified on 2026-10-30 with Python 3.12.4.

| Check | Result |
| --- | --- |
| Original file preservation | All 136 files in `file_migration.csv` remain at their recorded current paths |
| Unchanged original contents | 132 original files match their recorded original SHA-256 |
| Intentional content updates | Comparison notebook credential handling; three portable notebook helpers, including one syntax repair |
| Notebook schemas | All 21 current notebooks validated using `nbformat` |
| Python syntax | All 23 current Python files passed static parsing |
| Script arrangement | Every project `.py` file resides directly in `python_scripts/` |
| Saved notebook errors | None found by the static audit |
| Credential patterns | None found in notebook source/text outputs or Python source by the scoped audit |
| Protocol tests | Four passed: temporal information boundary, exact metrics, invalid split, aggregation/duplicate handling |
| Reference baseline | Completed on 18,776 rows and 789 observed daily means |
| Raw-data quality counts | Two missing calendar days and 14 observed days with fewer than 24 rows |
| Full notebook execution | Not performed; missing data, schemas and legacy paths require resolution |
| Existing plotting environment | Matplotlib import failed due to NumPy binary incompatibility |

The first test run could not access Windows' sandbox temporary directory; a permitted rerun outside that restriction passed all four tests. No model artifacts were deserialized. No packages were installed or changed. No files were uploaded, and no Git repository was initialized.

The preserved Python-in-an-`.ipynb` file was renamed to `python_scripts/xh_winters_gulam.py` without changing its bytes. Existing empty directories were retained. Original scientific calculations were not refactored during this organization pass.

GitHub Actions runs the standard-library audit and tests. It does not train models or assert full notebook reproducibility. The checked baseline is independent of the historical notebooks and their retained metrics.
