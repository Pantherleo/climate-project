# Research overview

## Scope and question

The experiments explore forecasting air quality measurements across Indian locations using historical observations. A defensible comparison asks whether learned or hybrid models improve on simple temporal baselines under the same target, split, horizon and information available at prediction time.

The existing files contain preprocessing, stationarity analysis, statistical forecasting, neural forecasting, and several hybrid combinations. They also include demonstration interfaces. These are experiment records rather than one integrated training application.

## Suggested reading order

1. `notebooks/01_preprocessing/aligarh_civil_preprocessing.ipynb`: location-specific preprocessing and modelling exploration; its referenced `Book1.xlsx` is not included.
2. `notebooks/01_preprocessing/preprocessing1.ipynb`: preprocessing and ensemble exploration.
3. `notebooks/02_forecasting/aqi_stationary.ipynb`: stationarity and forecasting exploration.
4. `notebooks/02_forecasting/Sarima.ipynb`, `prophet_aqi_ahad.ipynb`, `xg_winters_ahad.ipynb`, and `xgboost_lstm.ipynb`: individual model families and hybrid approaches.
5. `notebooks/04_exploratory/comparison.ipynb`: historical comparison and interface experiments; many cells depend on earlier state and external data.
6. `python_scripts/baseline_forecast.py`: independent, executable reference protocol using the included Delhi data.

## Reference protocol

The new baseline uses the included Delhi CSV, a daily mean of `pm2_5`, and the first 80% of observed days for training. The remaining observed days form a holdout. Three predictors are compared: a fixed training mean, the last observed daily value, and the mean of the seven most recent observed daily values.

This is rolling one-step evaluation: actual holdout observations become available only after predicting their day. It is not a fixed-origin forecast of the entire test interval. Missing calendar days are not imputed; adjacent predictions may span more than one calendar day. Partial days remain in the series and are counted in the quality report. Source units and timestamp timezone are not verified.

MAE and RMSE are in the original target scale. R² is reported relative to the test-target mean and is undefined for a constant target. This baseline is not directly comparable to historical notebook metrics with other targets or splits.

## Evidence needed for a research comparison

- Verify source, units, station coverage, timestamps, missingness and redistribution rights.
- Define one target and forecast horizon before comparing model families.
- Use chronological train/validation/test boundaries and fit transformations on training data only.
- Shift rolling features so that target-day observations cannot enter their own prediction.
- Tune only on training/validation windows; retain a final untouched test interval.
- Record seeds, library versions, dataset hashes, model configuration and split dates.
- Evaluate multiple temporal folds and report variability, per-location errors and failure cases.
- Compare against persistence and seasonal persistence, and test whether hybrid gains survive ablation.

These are research acceptance criteria, not claims that the historical notebooks already satisfy them.
