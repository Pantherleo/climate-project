# Current limitations and open work

- **Reproduction:** all historical notebooks have not been executed from a fresh kernel. Earlier cleanup cleared cells with saved error outputs, so some downstream cells may now lack definitions. Absence of saved errors does not imply successful execution.
- **Missing inputs:** referenced `AQI.csv`, `Book1.xlsx`, `sorted_aqi_hourly_dataset.csv` and several climate spreadsheets are absent. Three files named `AQI_of_different_Regions_Final.csv` contain headers only and were preserved in the archive.
- **Schema mismatch:** the local Delhi CSV has `date`, `co`, `no`, `no2`, `o3`, `so2`, `pm2_5`, `pm10`, and `nh3`. It has no `City`, `PM2.5`, or `Index Value` column. Legacy code expects several different schemas.
- **Paths:** absolute Windows paths and `/mnt/data` references persist in historical experiments. The new baseline and helper scripts use portable paths.
- **Forecast validity:** lag/rolling features, scaler fitting, temporal splits, residual training and hyperparameter tuning in historical experiments require a leakage review. Historical metrics should not be compared directly.
- **Target definition:** a PM2.5 concentration is not AQI. Confirm units and use an appropriate documented index calculation before claiming AQI prediction.
- **Provenance:** original source URLs, acquisition dates, sampling definitions, station metadata and licenses were not recorded consistently. The repository does not invent them.
- **Saved models:** training environments, dataset hashes and model-to-experiment lineage are unknown. Filenames alone do not establish validity. Two local pickle files exceed 100 MiB; artifacts are ignored by Git.
- **Security:** embedded API credentials were replaced in the comparison notebook. Their owner must rotate/revoke any previously exposed values. Saved pickle/joblib objects should only be loaded from trusted sources.
- **Demos:** interface notebooks are prototypes. They are not deployed or tested against current service SDKs.
- **Installed environment:** the existing system environment has NumPy 2.2.6 and a Matplotlib binary compiled against NumPy 1.x; importing Matplotlib failed during verification. Use a clean compatible environment before plotting or running notebooks. No global packages were changed.
- **Ownership:** contributor roles, institutional attribution and licensing require confirmation before release.

The repository preparation adds organization, traceability, a runnable reference and checks. It does not turn exploratory results into validated research findings.
