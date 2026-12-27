from google.colab import files
import io, zipfile, hashlib, time
import numpy as np, pandas as pd
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from scipy.spatial.distance import cdist
from xgboost import XGBRegressor
blob=next(iter(files.upload().values()))
assert hashlib.sha256(blob).hexdigest()=='9479a8728d7eb312cdd5b46604dbaf5b695fb732df7811d506c23358f2d17f8f'
z=zipfile.ZipFile(io.BytesIO(blob))
s=pd.read_csv(z.open('stations.csv')).set_index('station_id')
d=pd.read_csv(z.open('hours.csv'),parse_dates=['datetime_ist'])
cols=['pm25_ug_m3','pm10_ug_m3']
mat=[d.pivot(index='datetime_ist',columns='station_id',values=c)[s.index] for c in cols]
assert len(s)==33 and mat[0].index.equals(pd.date_range('2019-01-01','2024-12-31 23:00',freq='h'))
ok=mat[0].notna() & mat[1].notna()
mat=[a.where(ok) for a in mat]
# %%
xy=s[['longitude','latitude']].to_numpy()*[97.7,111.2]
geo=cdist(xy,xy)
geo/=geo.max()
poll=sum((1-a.loc[:'2023'].corr(min_periods=1000).to_numpy())/2 for a in mat)
assert np.isfinite(poll).all()
scores=[]
groups={}
for k in range(3,9):
    for alpha in [.25,.5,.75,1.]:
        dist=np.maximum(alpha*geo+(1-alpha)*poll,0)
        np.fill_diagonal(dist,0)
        labels=AgglomerativeClustering(n_clusters=k,metric='precomputed',linkage='average').fit_predict(dist)
        groups[k,alpha]=labels
        scores.append([k,alpha,min(np.bincount(labels)),silhouette_score(geo,labels,metric='precomputed')])
tab=pd.DataFrame(scores,columns=['k','geo_weight','min_size','geographic_silhouette'])
display(tab)
eligible=tab.query('min_size>=4').sort_values('geographic_silhouette',ascending=False)
if eligible.empty:
    raise ValueError('Review partitions before training. No candidate with four sites per region.')
best=eligible.iloc[0]
s['region']=groups[best.k,best.geo_weight]+1
display(s.sort_values('region'))
s.plot.scatter(x='longitude',y='latitude',c='region',cmap='tab10',figsize=(7,6))
# %%
# Pilot only. Region labels require review before the full study.
series={}
for region,g in s.groupby('region'):
    valid=ok[g.index].sum(axis=1)>=np.ceil(.75*len(g))
    series[str(region)]=pd.DataFrame({c:a[g.index].mean(axis=1).where(valid) for c,a in zip(cols,mat)})
series['Delhi']=sum(series[str(r)]*(len(g)/33) for r,g in s.groupby('region'))
pred=[]
for region,frame in series.items():
    for c,y in frame.items():
        X=pd.concat([y.ffill(limit=2).shift(i).rename('lag'+str(i)) for i in range(1,25)],axis=1)
        valid=X.notna().all(axis=1)&y.notna()&y.shift(1).notna()&y.shift(24).notna()
        train=valid&(y.index.year<2024)
        val=valid&(y.index.year==2024)&(y.index.month<=6)
        assert train.sum()>1000 and val.sum()>100
        model=XGBRegressor(n_estimators=150,max_depth=5,learning_rate=.05,tree_method='hist',n_jobs=2,random_state=42)
        t=time.perf_counter()
        model.fit(X[train],y[train])
        print(region,c,train.sum(),val.sum(),round(time.perf_counter()-t,2),'seconds')
        pred.append(pd.DataFrame(dict(region=region,pollutant=c,actual=y[val],persistence=y.shift()[val],seasonal=y.shift(24)[val],xgb=model.predict(X[val]))))
p=pd.concat(pred)
errors=p[['persistence','seasonal','xgb']].sub(p.actual,axis=0)
rmse=errors.pow(2).groupby([p.region,p.pollutant]).mean().pow(.5)
display(rmse)
rmse.plot.bar(figsize=(12,4),ylabel='Validation RMSE (ug/m3)')
with zipfile.ZipFile('pilot_results.zip','w',zipfile.ZIP_DEFLATED) as out:
    for name,data in dict(stations=s,candidates=tab,forecasts=p,rmse=rmse).items():
        out.writestr(name+'.csv',data.to_csv())
files.download('pilot_results.zip')
