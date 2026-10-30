# Experiment record template

Copy this record for each new or reproduced experiment. Mark unknown fields explicitly rather than inferring them from filenames.

| Field | Value |
| --- | --- |
| Experiment identifier and date | To be recorded |
| Research question | To be recorded |
| Contributor(s) | To be confirmed |
| Code revision | Git commit SHA |
| Notebook/script | Repository-relative path |
| Dataset source and permission | URL, access date, license |
| Dataset version | SHA-256 |
| Coverage and units | Stations, dates, timezone, target units |
| Target and forecast horizon | Exact definition |
| Missing-data handling | Training/inference policy |
| Train/validation/test boundaries | Exact dates and sample counts |
| Feature availability | When each feature becomes observable |
| Preprocessing | Fit scope and transformations |
| Model and tuning | Parameters, search space, validation scheme |
| Random seeds | All relevant libraries |
| Environment | Python, operating system, dependency lockfile, hardware |
| Baselines | Same data, target, horizon and split |
| Results | MAE, RMSE and justified additional metrics |
| Robustness | Temporal folds, uncertainty, location breakdown |
| Artifacts | Storage location, checksums and loading instructions |
| Limitations | Leakage checks, failure cases, assumptions |
| Reviewer and reproduction status | Person, date, executed commands |
