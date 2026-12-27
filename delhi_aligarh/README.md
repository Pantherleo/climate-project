# Air quality forecasting in Delhi and Aligarh

I used these notebooks to examine how forecast accuracy changes with monitoring frequency and forecast lead. The common benchmark is persistence, carrying the latest measurement forward.

## Getting started

From the root of a full clone, run these commands in a Python 3.11 environment.

```sh
cd delhi_aligarh
python -m pip install -r requirements.txt
python -m jupyter lab
```

Open any notebook and run all cells in order. Training switches default to False. The saved predictions let you check the results on a CPU. The first notebook reads 2.17 million station-hours, so allow a few GB of memory.

| Notebook | Question |
|---|---|
| [01 · Delhi](01_Delhi.ipynb) | How do I screen the 33 monitors and reconstruct the regional and citywide series? |
| [02 · Aligarh](02_Aligarh.ipynb) | How do I build the two sites and paired mean from 512 station-days? |
| [03 · Models](03_Models.ipynb) | Which lag windows are eligible, and how can I fit a Delhi model? |
| [04 · Ensembles](04_Ensembles.ipynb) | How were members selected, weights calibrated and held-out predictions scored? |
| [05 · Sensitivity](05_Sensitivity.ipynb) | How many high readings were detected? What happens when repeated gas targets are excluded? |
| [06 · Aligarh models](06_Aligarh_models.ipynb) | How do pooled forecasts compare with the original experiment and persistence? |

For optional fitting, install `python -m pip install -r training.txt` in the same environment. Start with the single Random Forest fit in 03. The final cell of 06 launches the longer Aligarh replication. Use a fresh run name for each independent run.

## Data and interpretation

* [Delhi panel](data/delhi_pm/top33_hourly.csv.gz) contains PM2.5 and PM10 in µg/m³ by station and IST timestamp, January 2019 through June 2026. Pandas reads gzip directly. The [station key](colab/regions/stations.csv) carries the fixed assignments. Coordinates are approximate. Three regional means receive weights 4/33, 16/33 and 13/33.
* The original [yug201 archive](https://www.kaggle.com/datasets/yug201/delhi-air-quality-cpcb-hourly-2010-2026) was reconciled with 264 annual [CPCB exports](https://airquality.cpcb.gov.in/ccr/repository/data). See the [export manifest](reports/cpcb_check/official_check.csv). OpenAQ supplemented the candidate inventory. The study panel uses the verified CPCB series. The eight-pollutant analysis includes derived daily values and common-hour daily means.
* [Aligarh samples](data/aligarh_samples.csv) contain corrected sample dates and intraday readings supplied by the Department of Civil Engineering, AMU. R denotes S.S. Nagar and C the commercial series, whose location headings vary. The [12 repeated gas profiles](reports/journal_audit/gas_pairs.csv) remain under review. Dates are irregular. The next sampled 24-hour mean is a different target from Delhi's next hour or next midnight.
* Delhi hourly selection uses January–June 2024 and calibration uses July–December 2024. Evaluation spans January 2025 through June 2026. Midnight and expanding-window comparisons revisit earlier evaluation periods. Treat those as retrospective. The sensitivity check excludes targets from scoring only.

## Files and reproducibility

The notebooks are the portable entry points. The original Python scripts in colab, reports, python_scripts and manuscript/work document the training, audit and plotting steps. Some historical utilities depend on local environments, the original workbook, raw CPCB files, DataMeet shapes, manuscript files or saved model checkpoints. Run those in a separate working copy as some write outputs. The notebooks use the included analysis data and frozen forecast tables. Data attribution and source terms apply separately to each collection.
