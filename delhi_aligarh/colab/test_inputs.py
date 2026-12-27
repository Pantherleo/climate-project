from study import *
frozen()
import csv
sites=list(csv.DictReader(open('colab/regions/stations.csv')))
dates=pd.date_range('2019-01-01','2026-06-30 23:00',freq='h')
ids=[x['station_id'] for x in sites];r=np.array([int(x['region']) for x in sites])
coverage=pd.read_csv('data/delhi_pm/coverage.csv')
counts=coverage[coverage.year.between(2019,2023)].groupby('station_id').both_hours.sum()
if set(counts.nlargest(33).index)!=set(ids):
    raise ValueError('Development-period panel differs from the fitted regional panel')
raw=pd.read_csv('data/delhi_pm/all_hourly.csv',parse_dates=['datetime_ist'])
raw=raw[raw.station_id.isin(ids)]
assert len(raw)==len(dates)*33 and set(raw.station_id)==set(ids)
a=[]
for key in ['pm25_ug_m3','pm10_ug_m3']:
 x=raw.pivot(index='datetime_ist',columns='station_id',values=key)
 assert x.index.equals(dates)
 a.append(x[ids].values.T)
a=np.stack(a,axis=2)
for row in a:
 flat=np.zeros(len(dates),bool)
 for v in row.T:
    starts=np.r_[0,np.where(np.diff(v)!=0)[0]+1]
    flat|=(np.arange(len(v))-np.repeat(starts,np.diff(np.r_[starts,len(v)]))>=23)
 row[flat|~np.isfinite(row).all(1)]=np.nan
Y=[]
for g in range(1,4):
 x=a[r==g];n=np.isfinite(x[:,:,0]).sum(0)
 Y.append(np.nansum(x,0)/np.where(n>=.75*len(x),n,np.nan)[:,None])
Y=np.stack(Y)
np.testing.assert_allclose(Y[:,:52608],np.load('colab/regional_checked.npz')['y'],atol=1e-9,rtol=0)
Y=np.concatenate([Y,np.average(Y,axis=0,weights=[4,16,13])[None]])
np.save(out/'inputs.npy',Y)
live('Verified 33 stations, 65,712 IST hours and exact development-period match.')
