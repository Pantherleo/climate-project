from study import *
import sys
frozen()
mode=sys.argv[1]
if mode=='stats':
 import joblib
 from prophet.serialize import model_from_json
 from statsmodels.tsa.statespace.sarimax import SARIMAX
 from statsmodels.tsa.statespace.exponential_smoothing import ExponentialSmoothing
else:
 import torch
 from torch import nn
 torch.set_num_threads(2)
 src=(d/'training.py.txt').read_text(encoding='utf8')
 exec('def make(kind):\n'+src[src.index('    conv='):src.index('    net=Model()')]+'    return Model()')
Y=np.load(out/'inputs.npy')
dates=pd.date_range('2019-01-01',periods=Y.shape[1],freq='h')
for i,tag in enumerate(tags):
 y=Y[i//2,:,i%2]
 a=pd.Series(y);v=a.ffill(limit=2)
 X=np.stack([v.shift(j) for j in range(24,0,-1)],1)
 pos=np.where((dates.year>=2024)&np.isfinite(X).all(1)&np.isfinite(y)&a.shift(24).notna().values&a.shift().notna().values)[0]
 sel=dates[pos].year==2024
 frame=pd.DataFrame({'time':dates[pos],'actual':y[pos],'persistence':y[pos-1],'seasonal':y[pos-24]})
 for m in (models[:5] if mode=='stats' else models[5:]):
    path=d/(tag+'_'+m+'.model')
    if m in ['XGB','RF']:pred=joblib.load(path).predict(X[pos])
    elif m=='Prophet':
        model=model_from_json(path.read_text(encoding='utf8'))
        pred=model.predict(pd.DataFrame(dict(ds=dates[pos],lag1=y[pos-1],lag24=y[pos-24])))['yhat'].values
    elif m in ['ARIMA','HW']:
        profile=np.nanmean(y[:168].reshape(7,24),0)
        model=SARIMAX(y,order=(5,1,0),enforce_stationarity=False) if m=='ARIMA' else ExponentialSmoothing(y,trend=True,damped_trend=True,seasonal=24,initialization_method='known',initial_level=profile.mean(),initial_trend=0.,initial_seasonal=(profile-profile.mean())[::-1].copy())
        pred=model.filter(np.array(json.loads(path.read_text())),cov_type='none').forecasts[0,pos]
        del model
    else:
        ck=torch.load(path,map_location='cpu',weights_only=True)
        net=make(m);net.load_state_dict(ck['state']);net.eval()
        T=torch.tensor((X[pos]-ck['mean'])/ck['sd'],dtype=torch.float32)[:,:,None]
        with torch.no_grad():pred=torch.cat([net(q) for q in T.split(512)]).numpy()*ck['sd']+ck['mean']
    ref=np.load(path.with_suffix('.npz'))
    assert np.array_equal(pos[sel],ref['positions']) and np.isfinite(pred).all()
    np.testing.assert_allclose(pred[sel],ref['pred'],rtol=1e-5,atol=.001,err_msg=tag+m)
    frame[m]=pred
 frame[~sel].to_csv(out/(tag+'_'+mode+'.csv.gz'),index=False)
 live(f'{tag} {mode} verified 2024 forecasts and predicted {(~sel).sum()} independent hours.')
