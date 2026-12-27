from calibrate import *
from sklearn.metrics import r2_score,mean_absolute_error,mean_squared_error
def assess(a,names,stage,group):
 for name in names:
  v=a[name];y=a.actual;err=v-y
  assert np.isfinite(err).all()
  metrics.append([tag,stage,group,name,len(v),mean_squared_error(y,v)**.5,mean_absolute_error(y,v),r2_score(y,v),mean_squared_error(y,v),err.mean(),100*abs(err/y).mean(),200*(abs(err)/(abs(v)+abs(y))).mean(),sum(v<0)])
def rm(v):return np.sqrt((v**2).mean())
def paired(x,left,right):
 e=x[[left,right]].sub(x.actual,axis=0).values**2
 for length in [3,5,7]:
  rng=np.random.default_rng(42);n=len(e)
  ix=(rng.integers(0,n-length+1,size=(5000,int(np.ceil(n/length)),1))+np.arange(length)).reshape(5000,-1)[:,:n]
  v=np.sqrt(e[ix].mean(1))
  ci.append([tag,left,right,length,rm(x[left]-x.actual)-rm(x[right]-x.actual),*np.percentile(v[:,0]-v[:,1],[2.5,97.5])])
def apply(a,name,method):
 r=lock['sets'][name];return a[r['members']].values@r[method]['w']
if (o/'comparison.csv').exists():raise RuntimeError('Scores already saved. Use a fresh run identifier.')
p=o/'locked.json';assert hashlib.sha256(p.read_bytes()).hexdigest()==(o/'locked.sha256').read_text()
locks=json.loads(p.read_text());metrics=[];summary=[];ci=[];old=pd.read_csv(prior/'summary.csv',index_col='series')
dates=frame('Mean_SO2',True).index
for tag in tags:
 lock=locks[tag];a=frame(tag,True);val=frame(tag)
 oldlock=json.loads((prior/tag/'choice.json').read_text())
 hist=pd.read_csv(prior/tag/'predictions.csv',parse_dates=['date'],index_col='date').query("phase=='test'")
 assert hist.index.equals(a.index)
 np.testing.assert_allclose(hist[['actual','Persistence']],a[['actual','Persistence']])
 a['original']=hist[oldlock['choice']]
 assert abs(rm(a.original-a.actual)-old.loc[tag,'RMSE'])<1e-7
 prev=oldlock['ensembles'][oldlock['choice']]
 a['old_weights_refit']=a[prev['members']].values@prev['weights']
 a['cv_single']=a[lock['single']]
 for mode in modes:
  for name in lock['sets']:a[name+'_'+mode]=apply(a,name,mode)
  a[mode]=apply(a,lock[mode],mode)
  val[mode]=apply(val,lock[mode],mode)
  a[mode+'_fixed']=apply(a,lock['pooled'],mode)
  for ref in ['original','Persistence','old_weights_refit']+(['pooled'] if mode!='pooled' else []):paired(a,mode,ref)
 a.to_csv(o/tag/'predictions.csv')
 val.to_csv(o/tag/'validation.csv')
 base=['Persistence','Mean7']+models
 names=base+['original','old_weights_refit','cv_single']+modes+[v+'_fixed' for v in modes]
 for stage,x,ms in [('validation',val,base+modes),('test',a,names)]:
  assess(x,ms,'all_'+stage,'all')
  for season_name,g in x.groupby('season'):assess(g,ms,stage,season_name)
 for k,g in val.groupby('fold'):assess(g,base,'validation','fold'+str(k))
 assess(a.loc[dates],names,'matched_test','all')
 assess(a,[name+'_'+mode for name in lock['sets'] for mode in modes],'all_test','all')
 assess(a,[name+str(seed) for name in nets for seed in range(42,45)],'all_test','all')
 assess(hist,base,'old_test','all')
 row=[tag,len(a),oldlock['choice'],lock['single'],*[lock[m] for m in modes]]
 summary.append(row+[rm(a[v]-a.actual) for v in ['Persistence','original','old_weights_refit','cv_single',*modes]])
df=pd.DataFrame(summary,columns='series n old_id single pooled_id balanced_id worst_id persistence original old_weights_refit cv_single pooled balanced worst'.split())
df.to_csv(o/'comparison.csv',index=False)
pd.DataFrame(metrics,columns='series stage group model n RMSE MAE R2 MSE bias MAPE sMAPE negatives'.split()).to_csv(o/'metrics.csv',index=False)
pd.DataFrame(ci,columns='series method reference block delta low high'.split()).to_csv(o/'paired.csv',index=False)
print(df.round(3).to_string(index=False))
log('Scored identical 2023 target dates and verified previous scores. See reports/aligarh_cv/comparison.csv.')

