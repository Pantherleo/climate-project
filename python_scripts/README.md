# Python scripts

All project `.py` files live in this folder.

| File | Role | Status |
| --- | --- | --- |
| `baseline_forecast.py` | Chronological daily pollutant baselines | Executable with the documented local CSV; standard library only |
| `audit_project.py` | Static notebook and script hygiene checks | Executable without research data |
| `test_research_tools.py` | Baseline metric, data and information-boundary tests | Synthetic inputs; standard library only |
| `_inspect_nb.py` | Summarize the comparison notebook | Portable notebook path |
| `_inspect_outputs.py` | Inspect selected historical outputs | Portable path; original syntax error corrected |
| `_dump_cells.py` | Re-extract selected comparison cells | Overwrites the matching `_cell_*.py` files when invoked |
| `_cell_*.py` | Historical zero-based comparison cell extracts | Preserved; some require external data or earlier notebook state |
| `xh_winters_gulam.py` | Historical Holt–Winters/XGBoost experiment | Formerly plain Python stored with an `.ipynb` extension; external input required |

Syntax validity does not establish that historical scripts run or produce valid forecasts. Run the new baseline for a documented executable reference.
