from common import *
import zipfile
summary=pd.read_csv(o/'comparison.csv')
metrics=pd.read_csv(o/'metrics.csv')
ci=pd.read_csv(o/'paired.csv')
w=pd.read_csv(o/'weights.csv')
lock=json.loads((o/'locked.json').read_text())
assert len(list(o.rglob('*.pt')))==675 and len(w)==243
assert len(pd.read_csv(o/'search.csv'))==1215
s="""# Aligarh | Expanding-window comparison

## Interpretation

Pooled and equal-season calibration each reduced RMSE relative to the original ensemble on eight of nine series. Residential NO₂ was the exception. In six of nine comparisons for each of these two approaches, the 95% paired five-observation block interval was wholly below zero. Worst-season calibration reduced error on seven of nine. Equal-season calibration slightly outperformed pooled calibration for the three NO₂ series only. Its largest absolute RMSE difference from pooled calibration was under 0.06 µg/m³.

Pooled and equal-season ensembles each improved on persistence for NO₂ in all three series. All three corresponding intervals included zero. Persistence remained better for all SO₂ and PM₁₀ series. The updated method improves the original ensemble overall, but the results give little support for preferring seasonal weighting over ordinary pooling. Retain the earlier experiment as the benchmark and report this as a retrospective extension.

### Test RMSE in µg/m³

|Series|Dates|Persistence|Original|Old weights on refits|Pooled CV|Equal seasons|Worst season|
|---|---:|---:|---:|---:|---:|---:|---:|
"""
for r in summary.itertuples():
 s+=f'|{r.series}|{r.n}|{r.persistence:.3f}|{r.original:.3f}|{r.old_weights_refit:.3f}|{r.pooled:.3f}|{r.balanced:.3f}|{r.worst:.3f}|\n'
s+="""
## Design

R denotes S.S. Nagar and C the commercial record. The latter has varying location labels. Mean uses the arithmetic average on dates observed at both sites. The original corrected 2021–2023 inputs were retained. Each outcome is a sampled 24-hour mean at the next sampling date, with no interpolation. Prophet assumes a known next sampling date. All other models use historical sample order. Predictions advance after each observation.

Four folds train on 104, 128, 163 and 187 observations respectively, each starting in January 2021. Validation targets are July–September 2022 (24), October–December 2022 (35), January–March 2023 (24) and April–June 2023 (24). The 107 validation forecasts per series cover DJF (24), MAM (24), JJAS (32) and ON (27). Fold scores for base models are out of sample. The assembled validation forecasts were used to choose members and calibrate weights, so ensemble scores on them are development diagnostics.

The final refit uses 211 observations through June 2023. July–December 2023 is the same evaluation period examined earlier. It includes no pre-monsoon dates and only December for winter. It cannot demonstrate year-round generalisation. The separate matched_test rows restrict all series to 42 shared test dates. Comparisons use identical dates within each series. The original commercial evaluation has 48 dates.

Five neural architectures use 14 historical samples, fold-specific training standardisation, Adam at 0.001, batch 16, and three seeds (42–44). We fixed training at 25 epochs per fit to keep each validation quarter out of early stopping. All 675 checkpoints were saved and replayed. This schedule differs from the earlier early-stopped models. ARIMA, damped Holt–Winters, Prophet, Random Forest and XGBoost retain their previous configurations. All statistical state forecasts were checked against truncated histories at the first and last origin of each fold.

ARIMA was the pooled validation winner among ten standalone models for all nine series. E1–E5 pair XGBoost with each network. E6–E8 pair Holt–Winters with XGBoost, LSTM and CNN–LSTM respectively. E9 combines the pooled validation winner in each of the statistical, tree and neural families. Pooled and balanced selection chose E9 throughout. Worst-season selection chose E6 for residential NO₂ and E9 otherwise.

For each combination, a single nonnegative, unit-sum vector was fitted across seasons. Pooled minimises overall RMSE. Balanced minimises the square root of the equally weighted mean of four seasonal MSEs. Worst minimises the largest seasonal RMSE. Five Bayesian searches per objective used a Matérn 5/2 Gaussian process and expected improvement with 10 initial and 30 adaptive evaluations. Seed 42 determines the reported choices. The remaining four seeds measure stability. The largest gap to a constrained numerical solution among the selected candidates was 0.015 µg/m³. All choices were saved before computing updated test scores.

The old_weights_refit comparison applies the old members and weights to newly fitted predictions. It separates changes from refitting (including the epoch change) from recalibration and member selection taken together. The balanced_fixed and worst_fixed columns hold the pooled ensemble membership fixed. None of these contrasts alone identifies a causal effect of seasonality.

Paired intervals use 5,000 moving-block resamples of squared errors with lengths 3, 5 and 7 observations, seed 42. Differences are method minus reference. Intervals condition on fitted models and are unadjusted for multiple comparisons. They exclude uncertainty from repeating selection, short seasonal histories and site identification.

## Files

- comparison.csv gives primary comparisons. metrics.csv includes fold, season and overall results, original and new standalone scores, seeds, all candidates and matched-date results.
- paired.csv gives interval endpoints. weights.csv and locked.json give optimisation results. search.csv gives best objective by evaluation.
- Each series directory contains validation and test forecasts, with quarterly checkpoint folders 1–4 and final refit folder 5 in the full archive.
- To rerun from the original project use a fresh output folder beside aligarh_512. Run nncv.py with arguments 0 1 in the chess environment, then basecv.py, calibrate.py, evaluate.py, plots.py and package.py in tfenv. Prophet requires the environment Library/bin on the Windows PATH. The existing scripts skip completed training folders. The full archive includes the required previous inputs and reference predictions. The data contain station measurements and should be shared only with appropriate permission.
"""
for tag in tags:
 a=pd.read_csv(o/tag/'predictions.csv')
 v=pd.read_csv(o/tag/'validation.csv')
 assert len(v)==107 and v.date.max()<a.date.min() and a.date.is_unique
 for method in ['pooled','balanced','worst']:
  rec=lock[tag]['sets'][lock[tag][method]]
  for x in [v,a]:
   np.testing.assert_allclose(x[rec['members']].values@rec[method]['w'],x[method])
  e=(a[method]-a.actual).values
  np.testing.assert_allclose(np.linalg.norm(e)/np.sqrt(len(e)),summary.set_index('series').loc[tag,method])
  g=v.assign(err=(v[method]-v.actual)**2).groupby('season').err.mean()
  obj={'pooled':np.mean((v[method]-v.actual)**2),'balanced':g.mean(),'worst':g.max()}[method]
  np.testing.assert_allclose(np.sqrt(obj),rec[method]['loss'])
assert len(ci)==297 and (ci.low<=ci.high).all()
(o/'README.md').write_text(s,encoding='utf8')
files=[f for f in o.rglob('*') if f.is_file() and '__pycache__' not in f.parts and f.name!='manifest.txt']
refs=[prior/v for v in ['R.csv','C.csv','Mean.csv','neural.py','prepare.py','summary.csv','README.md','audit.csv']]+[prior/t/v for t in tags for v in ['predictions.csv','choice.json']]
(o/'manifest.txt').write_text('\n'.join(hashlib.sha256(f.read_bytes()).hexdigest()+' '+f.relative_to(o.parent).as_posix() for f in files+refs))
for name,items in [('results',[f for f in files if len(f.relative_to(o).parts)<=2 and f.suffix!='.py']),('complete',files+refs+[o/'manifest.txt'])]:
 dest=o.parent/('Aligarh_CV_'+name+'.zip')
 with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
  for f in items:z.write(f,f.relative_to(o.parent))
 with zipfile.ZipFile(dest) as z:assert z.testzip() is None
 print(name,dest.stat().st_size)
log('COMPLETE | All selected predictions and seasonal objectives checked. Both archives verified. Open reports/aligarh_cv/README.md')
