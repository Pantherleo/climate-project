from study import *
import zipfile
lock=frozen()
m=pd.read_csv(out/'test_metrics.csv')
m['MSE']=m.RMSE**2
m.to_csv(out/'test_metrics.csv',index=False)
assert len(m)==408 and not m.duplicated(['series','forecast']).any()
assert np.isfinite(m.select_dtypes('number')).all().all()
rows=[]
for t in tags:
 f=pd.read_csv(out/(t+'_forecasts.csv.gz'))
 v=m[m.series==t].set_index('forecast').drop(columns='series')
 assert len(v)==51
 for name,row in v.iterrows():
    err=f[name]-f.actual
    np.testing.assert_allclose([np.sqrt(np.mean(err**2)),np.mean(abs(err)),1-np.mean(err**2)/np.var(f.actual)],row[['RMSE','MAE','R2']].values.astype(float))
 q=lock[t]['chosen'];x=lock[t]['ensembles'][q]
 rows.append([t,q,*v.loc[q+'_bayes'].values,' + '.join(x['models']),*x['weights']['bayes']])
s=pd.DataFrame(rows,columns=['series','id',*v.columns,'components','w1','w2','w3'])
s.to_csv(out/'selected_metrics.csv',index=False)
m[m.series.str.startswith('R3_')].to_csv(out/'R3_metrics.csv',index=False)
report=Path('LIVE_TRAINING.txt')
report.write_text(report.read_text().split('  COMPLETE | Verified 408')[0].rstrip()[:-8].rstrip()+'\n') if '  COMPLETE | Verified 408' in report.read_text() else None
live('COMPLETE | Verified 408 rows. Test metrics for locked Bayesian choices')
live(s.iloc[:,:10].round(4).to_string(index=False))
live('All models and weights: '+str((out/'test_metrics.csv').resolve()))
live('Graphs: '+str((out/'Delhi_ensemble_results.pdf').resolve()))
with zipfile.ZipFile(d/'Delhi_test_results.zip','w',zipfile.ZIP_DEFLATED) as z:
 for p in out.rglob('*'):
    if p.is_file() and not p.name.endswith(('_stats.csv.gz','_neural.csv.gz','.npy')):z.write(p,p.relative_to(out))
with zipfile.ZipFile(d/'Delhi_test_results.zip') as z:assert z.testzip() is None
