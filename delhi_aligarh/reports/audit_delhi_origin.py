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
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.statespace.exponential_smoothing import ExponentialSmoothing
from prophet.serialize import model_from_json
import joblib
rows=[]
for t,h,y,pos,X,f in datasets():
 pos=pos[pos>=52608];X=X[-len(pos):]
 for m in ['RF','XGB']:
  model=joblib.load(d/f'{t}_{m}.model' if h==1 else e/f'h24_{t}_stats{m}.joblib')
  np.testing.assert_allclose(model.predict(X),f[m],atol=.001)
 m=model_from_json((d/f'{t}_Prophet.model' if h==1 else e/f'{t}_prophet.json').read_text(encoding='utf8'))
 assert m.history.ds.max()<pd.Timestamp('2024-01-01')
 z=pd.DataFrame(dict(ds=f.index));z['lag'+str(h)]=X[:,-1];z['lag'+str(h+23)]=X[:,0]
 np.testing.assert_allclose(m.predict(z).yhat,f.Prophet,atol=.001)
 for m in ['ARIMA','HW']:
  params=json.loads((d/f'{t}_{m}.model').read_text())
  ix=int(np.argmax(abs(f[m]-f.actual)))
  a=y[:pos[ix]-h+1]
  profile=np.nanmean(a[:168].reshape(7,24),0)
  model=SARIMAX(a,order=(5,1,0),enforce_stationarity=False) if m=='ARIMA' else ExponentialSmoothing(a,trend=True,damped_trend=True,seasonal=24,initialization_method='known',initial_level=profile.mean(),initial_trend=0.,initial_seasonal=(profile-profile.mean())[::-1].copy())
  pred=model.filter(params,cov_type='none',low_memory=True).forecast(h)[-1]
  np.testing.assert_allclose(pred,f[m].iloc[ix],atol=1e-4)
  del model
 for m in ['ARIMA','HW','Prophet','RF','XGB','CNN','LSTM','BiLSTM','CNN_LSTM',('selected' if h==1 else 'robust')]:
  rows.append([t,h,m,len(f),int((f[m]<0).sum()),f[m].min(),np.mean((f[m]-f.actual)**2)**.5,np.mean((f[m].clip(lower=0)-f.actual)**2)**.5])
 print(t,h,'passed',flush=True)
r=pd.DataFrame(rows,columns='series lead model count negative minimum raw_RMSE clipped_RMSE'.split())
r.to_csv('reports/forecast_bounds_audit.csv',index=False)
print(r.groupby(['lead','model']).negative.sum())
