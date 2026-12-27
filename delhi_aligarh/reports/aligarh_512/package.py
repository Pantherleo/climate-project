from prepare import *
import zipfile
a=pd.read_csv(o/'summary.csv')
text="""# Aligarh | Two-station forecasting study

## Findings

Carrying the latest concentration forward had lower test RMSE than the calibration-selected ensemble in eight of nine tasks. Residential NO₂ was the sole exception. Its RMSE difference of −0.084 µg/m³ had a paired 95% interval of −0.240 to +0.080 using five-observation blocks. The data do not establish an ensemble advantage. Commercial SO₂ E9 reduced to RF alone and combined NO₂ E9 to Prophet alone. A candidate name does not guarantee that all components contributed.

### Test results

R denotes S.S. Nagar, C denotes the commercial series and Mean denotes a model fitted to the mean at shared dates. RMSE and MAE are in µg/m³. Each row compares the same dates within that task. The last two columns are retrospective, excluded from selection.

|Series|n|Selected single|Single RMSE|Persistence|Ensemble|RMSE|MAE|R²|Lowest test standalone|RMSE|
|---|---:|---|---:|---:|---|---:|---:|---:|---|---:|
"""
for r in a.itertuples():
 text+=f'|{r.series}|{r.n}|{r.single}|{r.single_RMSE:.3f}|{r.persistence:.3f}|{r.choice}|{r.RMSE:.3f}|{r.MAE:.3f}|{r.R2:.3f}|{r.test_best_base}|{r.test_best_RMSE:.3f}|\n'
text+="""
### Data provenance and corrections

The original auto-recovered workbook in Documents was read without editing. Its SHA-256 is in source.sha256. Only the three annual monitoring sheets were used. The separate 275-date experiment was excluded. The commercial headings refer to International Hostel/Abdullah Hall, AMU and CED over time. A single unchanged physical site cannot be confirmed. The combined average represents two monitored series only. No assertion is made about citywide exposure or instrument calibration.

|Year|R|C|Paired dates|
|---|---:|---:|---:|
|2021|56|56|56|
|2022|107|107|107|
|2023|90|96|90|
|Total|253|259|253|

The row-level audit contains 512 unique station dates and 7,680 finite nonnegative measurements. Each 24-hour mean uses six four-hour values for SO₂ and NO₂ and three eight-hour values for PM₁₀. The monitoring date denotes the source sampling day. No missing dates were interpolated. Date corrections used annual sheet, month heading, row sequence and day-first text. Of 206 Excel dates, 196 had swapped month and day. Ten were unchanged. Of 306 text dates, 304 were parsed directly. In rows 128 and 311 of Aligarh2022 the text 19/10/2023 between 18 and 20 October 2022 was interpreted as 19 October 2022. This is an inference.

Seven NO₂ mean and seven maximum formulas started at K instead of J. Including all readings lowered the seven means by 0.33–0.80 µg/m³ and left the maxima unchanged. On 30 December 2023 the missing commercial PM₁₀ maximum was 236. All summaries were recomputed. See audit.csv for raw values, formula text, original date and corrected date. exceptions.csv identifies the eight rows with summary issues. Date flags are in the audit action column.

### Evaluation design

The target is the next available sampled 24-hour mean. The interval varies and reaches 96 days in the archive. The sampling calendar is irregular. Prophet uses the target date, assuming it is scheduled in advance. The other approaches use sample order. Models use observed history as it becomes available, with no refitting on test outcomes.

- Fit on 163 dates per series through December 2022. Fourteen past samples give 149 supervised fitting windows. Scaling uses fitting data only.
- Select neural epochs, standalone and family winners on 24 dates in January–March 2023. Calibrate weights and candidate choice on 24 dates in April–June. Evaluate on July–December 2023. The second half of 2023 is a retrospective test, overlapping the historical archive. Seasonal shifts, uncertain station continuity and small samples limit generalisation.
- R and Mean have 42 test dates. C has 48. matched.csv additionally restricts scoring to the 42 dates common to all three series. Input histories still follow their own sampling schedules. Mean is computed before modelling by averaging the two concentrations with equal weights on shared dates.
- Persistence and the trailing seven-sample mean provide baselines. ARIMA(2,1,0) and damped additive Holt–Winters use rolling state updates with frozen parameters. The seven-observation seasonal period is not a calendar week. Truncated-history checks covered four origins per fit. Prophet includes annual harmonics of order three, a lag and trailing mean. RF uses 300 trees, depth six and minimum leaf three. XGBoost uses 150 trees, depth three, learning rate 0.05 and 80% row and column sampling.
- LSTM, BiLSTM, CNN, CNN–LSTM and ConvLSTM2D each use seeds 42–44. We average the three restored predictions. Adam minimises MSE, learning rate 0.001, dropout 0.20, batch 16, up to 60 epochs with patience eight. ConvLSTM2D uses seven consecutive frames of two readings, eight hidden channels and a 1-by-3 kernel. This is a temporal encoding with no spatial interpretation, different from the earlier single-frame implementation.
- E1–E5 pair XGB with the five networks in the order above. E6–E8 pair HW with XGB, LSTM and CNN–LSTM. E9 combines one validation winner from each family. Gaussian process optimisation uses a Matérn 5/2 kernel and expected improvement on nonnegative weights summing to one, ten initial and 30 adaptive evaluations. Seed 42 determines the choice, with four further seeds for stability. All nine choices were recorded before calculating test scores. Equal weights and constrained least squares are comparators. The intervals use 5,000 moving-block resamples with lengths 3, 5 and 7 observations. These are conditional on the fitted predictions, unadjusted for multiplicity and exploratory.

### Files and replication

R.csv, C.csv and Mean.csv are the corrected model inputs. all_metrics.csv includes MAE, RMSE, MSE, R², signed bias, MAPE and sMAPE, including individual seeds. weights.csv lists components in weight order. all_intervals.csv reports ensemble minus comparator RMSE. Each series directory contains predictions, optimisation traces, metrics and locked choices. The PDF contains 18 figure pages, with corresponding PNGs in figures. All 135 neural checkpoints were reloaded and predictions compared. The verification script independently reproduces 1,215 metric rows for MSE, RMSE, MAE and R².

In the project root run reports/aligarh_512/prepare.py with tfenv, then neural.py with arguments 0, 1 and 2 in three separate runs using the chess Python environment. Run base.py with tfenv and its Library/bin on the Windows PATH, then score.py, check.py, figures.py and package.py with tfenv. Preserve the original output folder before rerunning. The archive includes measurements and fitted models. Share only with appropriate permission.
"""
(o/'README.md').write_text(text,encoding='utf8')
files=[p for p in o.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name!='manifest.txt']
(o/'manifest.txt').write_text('\n'.join(hashlib.sha256(p.read_bytes()).hexdigest()+' '+p.relative_to(o).as_posix() for p in files))
for nm,items in [('Aligarh_512_complete',files+[o/'manifest.txt']),('Aligarh_512_corrected_data',[o/(n+'.csv') for n in ['audit','exceptions','R','C','Mean']]+[o/'README.md',o/'source.sha256'])]:
 dest=o.parent/(nm+'.zip')
 with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
  for p in items:z.write(p,p.relative_to(o.parent))
 with zipfile.ZipFile(dest) as z:assert z.testzip() is None
log('COMPLETE | Both ZIP archives verified. See reports/aligarh_512/README.md, summary.csv and Aligarh_512_figures.pdf.')
