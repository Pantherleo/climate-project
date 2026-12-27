from ext_common import *
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.statespace.exponential_smoothing import ExponentialSmoothing
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
import joblib
for i,tag in enumerate(tags):
 y,X,tr,tune,fit,pos=arrays(i,24)
 name='h24_'+tag+'_stats'
 if (folder/(name+'.npz')).exists():continue
 preds={}
 for m in ['RF','XGB']:
    model=RandomForestRegressor(n_estimators=100,max_depth=14,min_samples_leaf=3,n_jobs=2,random_state=42) if m=='RF' else XGBRegressor(n_estimators=150,max_depth=5,learning_rate=.05,n_jobs=2,random_state=42)
    model.fit(X[fit],y[fit])
    preds[m]=model.predict(X[pos])
    joblib.dump(model,folder/(name+m+'.joblib'))
 for m in ['ARIMA','HW']:
    params=json.loads((d/(tag+'_'+m+'.model')).read_text())
    profile=np.nanmean(y[:168].reshape(7,24),0)
    def build(v):
        if m=='ARIMA':return SARIMAX(v,order=(5,1,0),enforce_stationarity=False)
        return ExponentialSmoothing(v,trend=True,damped_trend=True,seasonal=24,initialization_method='known',initial_level=profile.mean(),initial_trend=0.,initial_seasonal=(profile-profile.mean())[::-1].copy())
    model=build(y)
    res=model.filter(params,cov_type='none')
    assert not np.any(model.ssm.state_intercept) and not np.any(model.ssm.obs_intercept)
    operator=model.ssm['design']@np.linalg.matrix_power(model.ssm['transition'],23)
    preds[m]=(operator@res.predicted_state[:,pos-23]).ravel()
    ref=build(y[:pos[0]-24+1]).filter(params,cov_type='none').forecast(24)[-1]
    np.testing.assert_allclose(ref,preds[m][0],atol=1e-5)
    del model,res
 assert np.isfinite(list(preds.values())).all()
 save(name,positions=pos,**preds)
 notify(tag+' 24h | RF, XGB, ARIMA and HW ready. State forecasts checked against truncated histories')
