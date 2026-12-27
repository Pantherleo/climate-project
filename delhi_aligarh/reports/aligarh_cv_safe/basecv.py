from common import *
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.statespace.exponential_smoothing import ExponentialSmoothing
from prophet import Prophet
from prophet.serialize import model_to_json
import joblib
def run(tag,k,o,d,y,X,n):
 a=pd.DataFrame(dict(date=d.date[n:].values,Persistence=y[n-1:-1],Mean7=X[n-14:,-7:].mean(axis=1)))
 for name,model in [('RF',RandomForestRegressor(n_estimators=300,max_depth=6,min_samples_leaf=3,random_state=42,n_jobs=2)),('XGB',XGBRegressor(n_estimators=150,max_depth=3,learning_rate=.05,subsample=.8,colsample_bytree=.8,n_jobs=2,random_state=42))]:
  model.fit(X[:n-14],y[14:n]);a[name]=model.predict(X[n-14:]);joblib.dump(model,o/(tag+'_'+name+'.joblib'))
 for name in ['ARIMA','HW']:
  def make(v):
   if name=='ARIMA':return SARIMAX(v,order=(2,1,0))
   return ExponentialSmoothing(v,trend=True,damped_trend=True,seasonal=7,initialization_method='known',initial_level=y[:7].mean(),initial_trend=0,initial_seasonal=(y[:7]-y[:7].mean())[::-1].copy())
  fit=make(y[:n]).fit(disp=False,maxiter=500)
  if not fit.mle_retvals['converged']:fit=make(y[:n]).fit(method='powell',disp=False,maxiter=500)
  assert fit.mle_retvals['converged']
  np.save(o/(tag+'_'+name+'.npy'),fit.params)
  a[name]=make(y).filter(fit.params).forecasts[0,n:]
  for ix in [n,len(y)-1]:
   np.testing.assert_allclose(make(y[:ix]).filter(fit.params).forecast()[0],a[name].iloc[ix-n],atol=1e-6)

 p=Prophet(yearly_seasonality=3,weekly_seasonality=False,daily_seasonality=False,uncertainty_samples=0)
 p.add_regressor('lag1');p.add_regressor('mean7')
 t=pd.DataFrame(dict(ds=d.date[14:].values,y=y[14:],lag1=X[:,-1],mean7=X[:,-7:].mean(axis=1)))
 p.fit(t.iloc[:n-14].copy(),seed=42)
 a['Prophet']=p.predict(t.iloc[n-14:].drop(columns='y').copy()).yhat.values
 (o/(tag+'_prophet.json')).write_text(model_to_json(p))
 a.to_csv(o/(tag+'_base.csv'),index=False)

 
 


 log(f'{tag} fold {k} | statistical and tree fits checked')
for tag in tags:
 for k,folder,d,y,X,n in folds(tag):
  if verify(folder,tag,'base',n):continue
  run(tag,k,folder,d,y,X,n)
  seal(folder,tag,'base',n)

