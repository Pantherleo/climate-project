# Air Quality Forecasting Research

[**Delhi and Aligarh study — start here**](delhi_aligarh/README.md) · Six Jupyter notebooks, the analysis datasets and saved forecasts.

A notebook-led collection of experiments on Indian air quality and pollutant forecasting, with statistical, machine learning, and hybrid time-series approaches.

The collection includes ARIMA/SARIMA, Holt–Winters, Prophet, XGBoost, LSTM and BiLSTM experiments, preprocessing notebooks, and prototype prediction interfaces. An independent, reproducible baseline provides a starting point for reviewing the work.

**Research status:** exploratory. Historical notebook outputs are retained as experiment records, not independently reproduced benchmark results. Some experiments need external datasets and path updates. No model superiority or deployment readiness is claimed.

## Start here

1. Read the [research overview](docs/RESEARCH_OVERVIEW.md) and [notebook catalogue](docs/NOTEBOOK_CATALOG.md).
2. Follow the [reproduction guide](docs/REPRODUCIBILITY.md) to run the baseline.
3. Review the [data documentation](data/README.md) and [limitations](docs/LIMITATIONS.md) before interpreting predictions.
4. Use the [GitHub preparation checklist](docs/GITHUB_PREPARATION.md) before publishing.

## Repository layout

```text
notebooks/
  00_collection/       Data collection experiments
  01_preprocessing/    Cleaning and feature preparation
  02_forecasting/      Statistical, neural and hybrid experiments
  03_demos/            Gradio, Streamlit and API prototypes
  04_exploratory/      Broader comparisons and work in progress
python_scripts/       All Python scripts, including baseline and audit tools
data/raw/             Local datasets (excluded from Git by default)
models/               Local model artifacts (excluded from Git)
saved_models/         Additional local model artifacts (excluded from Git)
reports/              Baseline results and existing figures
docs/                 Research, reproduction and migration documentation
archive/              Preserved unrelated coursework and legacy files (excluded from Git)
```

All original files were retained. [The migration manifest](docs/file_migration.csv) records original paths, current paths, and original SHA-256 hashes. A plain Python file previously named `.ipynb` is now `python_scripts/xh_winters_gulam.py`. Notebook filenames and historical cell identifiers are retained for traceability.

## Quick checks

Python 3.12 was used to verify the new tools. These commands require only the Python standard library:

```bash
python python_scripts/audit_project.py
python -m unittest discover -s python_scripts -p "test_*.py" -v
python python_scripts/baseline_forecast.py
```

The last command requires the local `data/raw/delhi_aqi.csv`. Raw data is intentionally excluded from Git until its source and redistribution terms are confirmed. A fresh GitHub clone can run the audit and tests without data. See [data acquisition requirements](data/raw/README.md) to reproduce the baseline.

The baseline aggregates available `pm2_5` observations into daily means, uses a chronological 80/20 split, and compares a fixed training mean, persistence, and a trailing mean. It predicts the next **observed** day and updates history only after each prediction. It does not compute regulatory AQI. [Recorded results](reports/baseline_reference/metrics.json) include the input checksum and date boundaries.

## Notebook environment

Create a virtual environment, activate it, then install the research dependencies:

```bash
python -m venv .venv
python -m pip install -r requirements.txt
python -m jupyterlab
```

Activation instructions and optional demo dependencies are in the [reproduction guide](docs/REPRODUCIBILITY.md). Requirements are inferred from imports and are **not** a validated lockfile. The original training environments were not recorded.

## Responsible interpretation and attribution

Pollutant concentration and AQI are different targets. Several historical experiments use PM2.5 as a proxy for an index; those outputs should be described as pollutant predictions unless a valid AQI conversion is applied. Data units, provenance, contributor roles, and redistribution permissions remain to be confirmed.

No license has been assigned automatically: authorship and data/model rights need confirmation before choosing one. Please credit the original contributors and data providers once verified. This repository is research material and should not be used for public health decisions.
