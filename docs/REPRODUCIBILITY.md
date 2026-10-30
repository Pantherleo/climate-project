# Reproduction guide

## Verified tools

The baseline, audit and protocol tests use only Python's standard library. They were run with Python 3.12.4. Run from the repository root:

```bash
python python_scripts/audit_project.py
python -m unittest discover -s python_scripts -p "test_*.py" -v
python python_scripts/baseline_forecast.py --output reports/runs/delhi_baselines
```

Generated files are `metrics.json` and `predictions.csv`. The metrics record input SHA-256, target, aggregation, split boundaries, quality counts and evaluation protocol. The baseline is deterministic for a fixed input file and arguments. `reports/baseline_reference/` contains the reviewed example generated during repository preparation.

Raw data is local and ignored by Git. A clone needs the exact input file to reproduce the numerical reference. See `data/raw/README.md`; the checksum in the recorded metrics identifies the file. A synthetic fixture used in the tests does not replace the research dataset.

Prediction CSVs also remain local because they contain source observations. Only aggregate reference metrics are prepared for ordinary Git tracking.

## Full research environment

PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m jupyterlab
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyterlab
```

For demo notebooks, install `requirements-demos.txt` instead. The dependency lists reflect imports, not a tested historical environment. TensorFlow, Prophet and legacy SDK compatibility must be verified for the chosen platform. Once a full notebook run succeeds, save the exact environment with `python -m pip freeze > environment-lock.txt` and record the platform.

## Historical notebooks and extracted scripts

Notebook paths have changed; the migration manifest records every move. Machine-specific paths in the experiments have been retained so that scientific code was not silently rewritten. Replace them explicitly with the intended dataset paths before execution. A notebook can locate the project root without depending on the working directory:

```python
from pathlib import Path
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents]
            if (p / "docs" / "file_migration.csv").is_file())
DATA = ROOT / "data" / "raw"
```

Do not substitute one CSV for another simply because a filename matches: the included Delhi file has `pm2_5` and no `City` column, while many legacy experiments expect `City` and `PM2.5`.

The `_cell_*.py` files are historical extracts, not a supported command-line training pipeline. Some depend on notebook variables. Their names retain original zero-based cell indices. `_inspect_nb.py`, `_inspect_outputs.py`, and `_dump_cells.py` now locate the comparison notebook relative to the project root. The dump tool overwrites corresponding extracted files when deliberately invoked.

## Optional API credentials

Notebook API calls now read `GEMINI_API_KEY` or `OPENAI_API_KEY` from the process environment. For example, set `$env:GEMINI_API_KEY` in PowerShell before launching Jupyter, using your own key locally. `.env.example` documents variable names; `.env` is not loaded automatically. Never commit real values. Previously embedded keys should be revoked or rotated by their owner.

## Verification boundaries

Static audit checks notebook JSON, saved error outputs, likely credentials in source/text outputs, and Python syntax. It reports legacy paths and oversized model artifacts. It does not execute experiments, prove scientific correctness, scan binary files, or replace a comprehensive secret scanner. CI runs the audit and synthetic protocol tests without downloading data or loading pickle files.
