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

p=Path('reports/delhi_sensitivity');p.mkdir(exist_ok=True)
sites=pd.read_csv('colab/regions/stations.csv')
raw=pd.read_csv('data/delhi_pm/top33_hourly.csv',parse_dates=['datetime_ist'])
a=np.stack([raw.pivot(index='datetime_ist',columns='station_id',values=k).loc[dates,sites.station_id].values for k in ['pm25_ug_m3','pm10_ug_m3']],2)
flat=np.zeros(a.shape[:2],bool)
for i in range(33):
 for u in a[:,i,:].T:
  start=np.r_[0,np.where(np.diff(u)!=0)[0]+1]
  flat[:,i]|=np.arange(len(u))-np.repeat(start,np.diff(np.r_[start,len(u)]))>=23
a[flat|~np.isfinite(a).all(2)]=np.nan
Z=Y.copy();events=[];summary=[]
for i in range(3):
 ids=np.where(sites.region==i+1)[0]
 for j,pm in enumerate(['PM25','PM10']):
  u=a[:,ids,j];n=np.isfinite(u).sum(1)
  m=np.nansum(u,axis=1)/np.where(n>=len(ids)*.75,n,np.nan)
  np.testing.assert_allclose(Y[i,:,j],m)
  v=np.nan_to_num(u,nan=-1);r=np.sort(v,axis=1)
  top,second=r[:,-1],r[:,-2];gap=top-second
  ok=np.isfinite(m);threshold=max(100,np.quantile(gap[ok&(dates.year<2024)],.99))
  flag=ok&(top>3*second)&(gap>threshold)
  Z[i,flag,j]-=gap[flag]/n[flag]
  for k in np.where(flag)[0]:
   sid=ids[v[k].argmax()]
   events.append([dates[k],i+1,pm,sites.station_id[sid],sites.station[sid],top[k],second[k],threshold,n[k],m[k],Z[i,k,j],a[k,sid,1-j],a[k-1,sid,j] if k else None])
  summary.append([i+1,pm,threshold,*[sum(flag&x) for x in [dates.year<2024,dates.year==2024,dates.year>=2025]],sum(ok&(top>=990)&(dates.year>=2025)),sum(ok&(top>=990)&~flag&(dates.year>=2025))])
Z[3]=np.average(Z[:3],axis=0,weights=[4,16,13])
assert np.array_equal(np.isfinite(Y),np.isfinite(Z))
np.save(p/'sensitivity_inputs.npy',Z)
pd.DataFrame(events,columns='time_IST region pm id station peak next_highest gap_limit reporting original capped other_pollutant prior_hour'.split()).to_csv(p/'station_flags.csv',index=False)
s=pd.DataFrame(summary,columns='region pm limit train validation test test_peak_ge990 retained_ge990'.split())
s.to_csv(p/'screen.csv',index=False);print(s.to_string(index=False))
c=pd.read_csv('data/delhi_pm/coverage.csv')
for year in (2022,2023):
 rank=c[c.year<=year].groupby('station_id').both_hours.sum().nlargest(33)
 assert set(rank.index)==set(sites.station_id)
 if year==2023:sites.assign(training_paired_hours=sites.station_id.map(rank)).to_csv(p/'frozen_panel.csv',index=False)

