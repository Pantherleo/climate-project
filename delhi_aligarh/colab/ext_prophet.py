from ext_common import *
from prophet import Prophet
from prophet.serialize import model_to_json
for i,tag in enumerate(tags):
 y,X,tr,tune,fit,pos=arrays(i,24)
 def design(ix):return pd.DataFrame(dict(ds=dates[ix],lag24=X[ix,-1],lag47=X[ix,0]))
 model=Prophet(yearly_seasonality=True,weekly_seasonality=True,daily_seasonality=False,uncertainty_samples=0)
 model.add_regressor('lag24');model.add_regressor('lag47')
 model.fit(design(fit).assign(y=y[fit]),seed=42)
 pred=model.predict(design(pos))['yhat'].values
 assert np.isfinite(pred).all()
 (folder/(tag+'_prophet.json')).write_text(model_to_json(model))
 save(tag+'_prophet',positions=pos,pred=pred)
 notify(tag+' 24h Prophet saved')
