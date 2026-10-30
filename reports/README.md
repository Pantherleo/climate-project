# Research outputs

`baseline_reference/metrics.json` and `baseline_reference/predictions.csv` record the deterministic baseline run performed during repository preparation. They include data hash, holdout boundaries and predictions for inspection. They are not results from the historical neural or hybrid models.

`runs/` is ignored by Git and is the default location for new local baseline runs.

`figures/output.png` is an existing figure preserved from the original project. Its producing experiment and exact input lineage have not been verified, so it is not used as evidence of baseline performance.

Prediction CSVs contain observed source values and remain local under `.gitignore` pending data-sharing permission. The aggregate metrics JSON is available for review.

## Reference results

Target: daily mean of `pm2_5`, with unverified source units. Training: 631 observed days, 2020-11-25 through 2022-08-18. Holdout: 158 observed days, 2022-08-19 through 2023-01-24. Evaluation is rolling one-step-ahead, not a fixed-origin multi-day forecast.

| Baseline | MAE | RMSE | R² |
| --- | ---: | ---: | ---: |
| Fixed training mean | 138.784 | 176.660 | -0.059 |
| Last observed value | 109.692 | 146.182 | 0.275 |
| Mean of last seven observations | 118.031 | 148.059 | 0.256 |

These values describe this particular holdout only. They do not validate historical hybrid models or constitute regulatory AQI performance.
