from windows import *
import joblib
from prophet.serialize import model_from_json
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.statespace.exponential_smoothing import ExponentialSmoothing
err={}
for tag,k,p,tr,x,z in inputs():
 def check(m,y):
  err[m]=max(err.get(m,0),abs(z[m]-y).max())
 for m in ['RF','XGB']:
  model=joblib.load(p/f'{tag}_{m}.joblib')
  check(m,model.predict(x))
 model=model_from_json((p/f'{tag}_prophet.json').read_text())
 assert pd.Timestamp(model.history.ds.max())==pd.Timestamp(tr.index[-1])
 np.testing.assert_allclose(model.history.y,tr.values[14:])
 check('Prophet',model.predict(pd.DataFrame(dict(ds=pd.to_datetime(z.index),lag1=x[:,-1],mean7=x[:,-7:].mean(1)))).yhat.values)
 for m in ['HW','ARIMA']:
  params=np.load(p/f'{tag}_{m}.npy')
  seq=np.r_[tr.values,z.actual.values]
  def make(y):
   if m=='ARIMA':return SARIMAX(y,order=(2,1,0))
   return ExponentialSmoothing(y,trend=True,damped_trend=True,seasonal=7,initialization_method='known',initial_level=y[:7].mean(),initial_trend=0,initial_seasonal=(y[:7]-y[:7].mean())[::-1])
  v=make(seq).filter(params,cov_type='none').get_prediction(start=len(tr)).predicted_mean
  j=np.argmax(abs(v-z.actual.values))
  np.testing.assert_allclose(make(seq[:len(tr)+j]).filter(params,cov_type='none').forecast()[0],v[j],atol=.00001)
  check(m,v)
print(err);assert max(err.values())<.0001
