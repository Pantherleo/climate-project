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
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.statespace.exponential_smoothing import ExponentialSmoothing
from prophet.serialize import model_from_json
import joblib
cache={}
for t,h,y,z,pos,X,V,f in runs():
 out={}
 for m in ['RF','XGB']:
  model=joblib.load(d/f'{t}_{m}.model' if h==1 else e/f'h24_{t}_stats{m}.joblib')
  out[m]=model.predict(V)
 model=model_from_json((d/f'{t}_Prophet.model' if h==1 else e/f'{t}_prophet.json').read_text(encoding='utf8'))
 q=pd.DataFrame(dict(ds=f.index));q['lag'+str(h)]=V[:,-1];q['lag'+str(h+23)]=V[:,0]
 out['Prophet']=model.predict(q).yhat.values
 for m in ['ARIMA','HW']:
  if h==1:
   params=json.loads((d/f'{t}_{m}.model').read_text())
   profile=np.nanmean(y[:168].reshape(7,24),0)
   model=SARIMAX(z,order=(5,1,0),enforce_stationarity=False) if m=='ARIMA' else ExponentialSmoothing(z,trend=True,damped_trend=True,seasonal=24,initialization_method='known',initial_level=profile.mean(),initial_trend=0.,initial_seasonal=(profile-profile.mean())[::-1].copy())
   res=model.filter(params,cov_type='none')
   op=model.ssm['design']@np.linalg.matrix_power(model.ssm['transition'],23)
   cache[m]=(op@res.predicted_state).ravel()
   out[m]=res.forecasts[0,pos].copy()
   del res,model
  else:out[m]=cache[m][pos-23]
 np.savez(p/f'{t}_{h}_stats.npz',pos=pos,**out)
 print(t,h,flush=True)
