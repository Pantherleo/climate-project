# Data documentation

Raw research inputs are stored locally in `raw/` and excluded from Git pending provenance and redistribution review. No dataset license is assumed.

| Local input | Known contents | Unresolved metadata |
| --- | --- | --- |
| `raw/delhi_aqi.csv` | 18,776 rows; timestamp and eight pollutant columns | Source URL, station coverage, units, timezone, license |
| `raw/imd/RF25_2021.nc` | Existing NetCDF file, approximately 25 MB | Variables, coverage, acquisition method and permitted use not independently verified |
| `raw/imd/RF25_2022.nc` | Existing NetCDF file, approximately 25 MB | Same metadata review required |

The Delhi column names are `date`, `co`, `no`, `no2`, `o3`, `so2`, `pm2_5`, `pm10`, `nh3`. The baseline validates timestamps, finite nonnegative target values and duplicate timestamps. It reports incomplete and missing days; it does not establish source quality.

Header-only AQI CSVs, a legacy workbook, unrelated prediction tables and UI interaction logs are preserved under `archive/amity/`. They are not treated as validated research inputs.

Several notebook dependencies are absent. See `docs/LIMITATIONS.md`. Before sharing a dataset, record its source URL, access date, checksum, schema, units, temporal/geographic coverage, processing steps and license.
