import os
for n in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[n]='1'
from pathlib import Path
import numpy as np,pandas as pd,json
d=Path('reports/runs/delhi_local/7a1507667c67')
o=d/'independent';e=d/'extended'
Y=np.load(o/'inputs.npy')
dates=pd.date_range('2019-01-01',periods=Y.shape[1],freq='h')
def windows(y,h):
 u=pd.Series(y).ffill(limit=2).to_numpy()
 pos=np.arange(23+h,len(y))
 if h==24:pos=pos[pos%24==0]
 X=np.lib.stride_tricks.sliding_window_view(u,24)[pos-23-h]
 ok=np.isfinite(X).all(1)&np.isfinite(y[pos])&np.isfinite(y[pos-h])&np.isfinite(y[pos-24])
 return pos[ok],X[ok]
def datasets():
 for i,r in enumerate(['R1','R2','R3','Delhi']):
  for j,m in enumerate(['PM25','PM10']):
   t=r+'_'+m;y=Y[i,:,j]
   for h in [1,24]:
    pos,X=windows(y,h)
    f=pd.read_csv(o/(t+'_forecasts.csv.gz') if h==1 else e/('pred_24_'+t+'.csv.gz'),index_col=0,parse_dates=True)
    assert f.index.equals(dates[pos[pos>=52608]])
    yield t,h,y,pos,X,f

p=Path('reports/delhi_sensitivity')
Z=np.load(p/'sensitivity_inputs.npy')
def runs():
 for t,h,y,pos,X,f in datasets():
  i,j=t.split('_');z=Z[['R1','R2','R3','Delhi'].index(i),:,int(j=='PM10')]
  pos2,V=windows(z,h);assert np.array_equal(pos2,pos)
  sel=pos>=52608
  yield t,h,y,z,pos[sel],X[sel],V[sel],f
lock=json.loads((o/'locked.json').read_text());extra=json.loads((e/'frozen.json').read_text())
models=['persistence','seasonal','ARIMA','HW','Prophet','RF','XGB','CNN','LSTM','BiLSTM','CNN_LSTM']
rows=[];summary=[];neg=[];forecasts=[]
for t,h,y,z,pos,X,V,f in runs():
 a=f[models].copy();b=a.copy()
 for k in ['stats','nn']:
  r=np.load(p/f'{t}_{h}_{k}.npz')
  np.testing.assert_array_equal(r['pos'],pos)
  for m in r.files[1:]:b[m]=r[m]
 b['persistence']=z[pos-h];b['seasonal']=z[pos-24]
 assert np.isfinite(b.values).all()
 rec=lock[t] if h==1 else extra['24_'+t]
 sel=rec['chosen' if h==1 else 'robust']
 for key,v in rec['ensembles' if h==1 else 'sets'].items():
  w=v['weights']['bayes'] if h==1 else v['robust']['weights']
  for g in [a,b]:g[key]=g[v['models']].values@w
  np.testing.assert_allclose(a[key],f[key+('_bayes' if h==1 else '_robust')],atol=1e-6)
 actual=f.actual.to_numpy()
 np.testing.assert_allclose(actual,y[pos])
 assert min(actual)>0
 runscores={}
 for method,g in [('original',a),('floor',a.clip(lower=0)),('screen',b),('both',b.clip(lower=0))]:
  if method in ('floor','both'):
   assert g.min().min()>=0
   g.assign(actual=actual,selected=g[sel]).to_csv(p/f'{method}_{t}_{h}.csv.gz',index_label='time_IST')
  for m in g:
   u=g[m].to_numpy();err=u-actual
   score=[np.sqrt(np.mean(err**2)),np.mean(abs(err)),1-np.mean(err**2)/actual.var(),np.mean(err**2),np.mean(err),100*np.mean(abs(err/actual)),200*np.mean(abs(err)/(abs(u)+actual))]
   rows.append([t,h,m,m==sel,method,len(u),sum(u<0),*score])
   if method=='original':
    for ix in np.where(u<0)[0]:neg.append([t,h,m,m==sel,f.index[ix],actual[ix],u[ix]])
   if m==sel:runscores[method]=score[0]
 x=a[sel];q=b[sel].clip(lower=0)
 s=pd.DataFrame(dict(old=(x-actual)**2,new=(q-actual)**2,n=1))
 blocks=s.groupby((s.index-pd.Timestamp('2025-01-01')).days//7).sum().values
 z1=blocks[np.random.default_rng(42).integers(len(blocks),size=(2000,len(blocks)))].sum(1)
 ci=np.percentile(np.sqrt(z1[:,1]/z1[:,2])-np.sqrt(z1[:,0]/z1[:,2]),[2.5,97.5])
 delta=runscores['both']-runscores['original']
 summary.append([t,h,sel,len(x),*runscores.values(),delta,*ci,100*(-delta)/runscores['original']])
 forecasts.append(pd.DataFrame(dict(series=t,lead=h,observed=actual,original=x,floor=x.clip(lower=0),screen=b[sel],both=q),index=f.index))
r=pd.DataFrame(rows,columns='series lead model selected variant n negatives RMSE MAE R2 MSE bias MAPE_pct sMAPE_pct'.split())
r.to_csv(p/'all_metrics.csv',index=False)
assert len(r)==1216
assert (r[r.variant=='floor'].RMSE.values<=r[r.variant=='original'].RMSE.values+1e-8).all()
pd.DataFrame(neg,columns='series lead model selected time_IST actual raw_prediction'.split()).to_csv(p/'negative_predictions.csv',index=False)
pd.concat(forecasts).to_csv(p/'selected_forecasts.csv.gz',index_label='time_IST')
s=pd.DataFrame(summary,columns='series lead id n original floor screen both delta lower upper gain_pct'.split())
s.to_csv(p/'comparison.csv',index=False);print(s.round(4).to_string(index=False))

