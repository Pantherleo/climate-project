from analyse import *
import zipfile
import math
check()
m=pd.read_csv(O/'metrics.csv');cal=read(O/'calendar.csv');w=pd.read_csv(O/'components.csv')
assert (w.loc[w.method.isin(['pooled','balanced','worst']),'Prophet_weight']==0).all()
pred=pd.read_csv(O/'forecasts.csv',parse_dates=['date'])
ci=pd.read_csv(O/'intervals.csv');assert (ci.lower<=ci.upper).all()
for series,g in pred.groupby('series'):
 g=g.set_index('date');r=series.split('_')[0]
 for sub in m[m.series==series]['sample'].unique():
  if sub=='native':a=g
  else:
   if sub in ['origin','shared','history14']:ix=cal[sub]
   else:
    l,h={'3d':(3,3),'4d':(4,4),'5to7d':(5,7),'3to4d':(3,4)}[sub]
    ix=cal.C_gap.between(l,h)&(cal.C_gap==cal.R_and_Mean_gap)
   a=g.loc[cal.index[ix]]
  z=m[(m.series==series)&(m['sample']==sub)]
  for row in z.itertuples():
   assert len(a)==row.n
   y=a.actual.to_numpy();v=a[row.model].to_numpy();e=v-y
   np.testing.assert_allclose([row.RMSE,row.MAE,row.R2,row.bias,row.MSE,row.MAPE,row.sMAPE],[np.linalg.norm(e)/math.sqrt(len(a)),np.linalg.norm(e,1)/len(a),1-e.dot(e)/sum((y-y.mean())**2),sum(e)/len(e),e.dot(e)/len(e),100*np.mean(abs(e/y)),200*np.mean(abs(e)/(abs(y)+abs(v)))],atol=1e-9)
  q=z.set_index('model').RMSE
  for i in ci[(ci.series==series)&(ci['sample']==sub)].itertuples():
   assert abs(q[i.method]-q[i.reference]-i.delta)<1e-8
assert m.shape[0]>1500
print(len(m),len(ci))
S=O.parent/'aligarh_cv_safe'
(S/'README.md').write_text("""# Guarded Aligarh CV scripts for future use

Use this folder for future fits. The archived aligarh_cv scripts are kept unchanged for reproducibility. Use the existing sibling aligarh_512 data and model definitions. In PowerShell set $env:ALIGARH_RUN to a new identifier using letters, digits, underscores and hyphens. Run nncv.py 0 1 with chess, then basecv.py, calibrate.py, evaluate.py and plots.py with tfenv. These commands are for future training only. Run test_guard.py for a synthetic no-training check.

Each run has a dedicated runs subfolder. Input and code hashes, training sample counts, fold identity, all required model files and prediction CSVs are checked before resuming. Calibration and evaluation verify both families of checkpoints. Incomplete or changed folders require a new run name. Run one writer per fold and stage. Preserve the same software environment, since library versions are not included in the fingerprint. These scripts were compiled and guard tests exercised without running a new fit.
""",encoding='utf8')
(O/'README.md').write_text("""# Aligarh matched-interval sensitivity

The seven-page PDF contains comparative tables and charts. The original 512-observation and expanding-window results are unchanged. This retrospective analysis uses frozen test predictions. It does not establish independent confirmation or performance in March–May. No training, re-selection, or Bayesian weight search was performed.

- calendar.csv gives the previous sampled date and gap for each target. Native uses all available test dates per series, shared requires both sites, origin requires the same previous date, history14 requires the same 14 prior dates. Gap subsets divide the 41 matched origins. The 3to4d subset overlaps the individual 3d and 4d groups. Older histories and fitted statistical states may still differ. The commercial label changes over the archive. Mean is an equal two-site concentration average.
- comparison.csv contains RMSE in source units. metrics.csv includes MAE, MSE, R², signed bias (forecast minus observed), MAPE and sMAPE. Original denotes the earlier selected ensemble, pooled the CV-selected ensemble. The fixed variants retain the pooled members. old_weights_refit retains the original weights and members on the refitted base forecasts. cv_single is the selected individual model. HW, RF, XGB and Mean7 denote Holt–Winters, Random Forest, XGBoost and the seven-sample mean.
- components.csv gives the Prophet weight and full mixture. The no_date suffix denotes dropping Prophet from a frozen mixture and renormalising other weights. When Prophet alone was used the result is undefined, stored as an empty cell. This check does not address indirect effects of having Prophet in the original selection pool.
- intervals.csv gives method minus comparator RMSE, using 5,000 paired resamples of nonempty calendar blocks starting 1 July 2023, seed 42. Blocks are 14, 21 and 28 days. At 41 matched origins only nine nonempty 21-day blocks remain. Intervals are descriptive and unadjusted. influence.csv omits one common date from scoring at a time, leaving later predictions untouched. The three site series share observations and are statistically dependent.
- Reproduce from the project using tfenv with analyse.py, report.py and verify.py. These require the original sibling archives and the earlier audit. Checkpoints stay in the original location. The guarded scripts in aligarh_cv_safe are for future runs. The training workflow was not rerun. The bundle contains observed measurements, so keep it private unless sharing is authorised.
""",encoding='utf8')
files=[p for p in O.iterdir() if p.is_file() and p.name not in ['manifest.txt','guard.py','guards.py','test_guard.py']]+[p for p in S.iterdir() if p.is_file()]
(O/'manifest.txt').write_text('\n'.join(hashlib.sha256(p.read_bytes()).hexdigest()+' '+p.relative_to(O.parent).as_posix() for p in files))
dest=O.parent/'Aligarh_matched_review.zip'
with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
 for p in files+[O/'manifest.txt']:z.write(p,p.relative_to(O.parent))
with zipfile.ZipFile(dest) as z:assert z.testzip() is None
log(f'COMPLETE | {len(m)} metric rows and {len(ci)} contrasts checked. Guard tests passed. See reports/aligarh_match/Aligarh_interval_review.pdf and reports/Aligarh_matched_review.zip.')
