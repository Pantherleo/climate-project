"""Rebuild paired region means by station ID and explicit IST hour."""
import csv,io,zipfile,datetime as dt
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parent
sites=list(csv.DictReader(open(p/'regions/stations.csv')))
ids={v['station_id']:i for i,v in enumerate(sites)}
regions=np.array([int(v['region']) for v in sites])
assert len(ids)==33 and np.bincount(regions).tolist()==[0,4,16,13]
dates=[str(dt.datetime(2019,1,1)+dt.timedelta(hours=i)) for i in range(52608)]
idx={t:i for i,t in enumerate(dates)}
a=np.full((33,len(idx),2),np.nan)
seen=np.zeros(a.shape[:2],bool)
with zipfile.ZipFile(p/'delhi_dev.zip') as z:
 with z.open('hours.csv') as f:
    for row in csv.DictReader(io.TextIOWrapper(f)):
        i,k=ids[row['station_id']],idx[row['datetime_ist']]
        assert not seen[i,k],row
        seen[i,k]=True
        for j,key in enumerate(['pm25_ug_m3','pm10_ug_m3']):
            if row[key]:
                v=float(row[key]);assert np.isfinite(v) and v>=0
                a[i,k,j]=v
assert seen.all()
flat=np.zeros(a.shape[:2],bool)
with open(p/'regions/quality.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['station','split','paired','PM25_above_PM10','flat24_flagged','longest_PM25','longest_PM10'])
 for i,site in enumerate(sites):
    runs=[]
    for row in a[i].T:
        edges=np.r_[0,np.where(np.diff(row)!=0)[0]+1,len(row)]
        count=np.arange(len(row))-np.repeat(edges[:-1],np.diff(edges))+1
        count[~np.isfinite(row)]=0
        runs.append(count);flat[i]|=count>=24
    for part,sl in [('train',slice(0,43824)),('validation',slice(43824,None))]:
        x=a[i,sl]
        w.writerow([site['station_id'],part,np.isfinite(x).all(1).sum(),(x[:,0]>x[:,1]).sum(),flat[i,sl].sum(),*(c[sl].max() for c in runs)])
a[~np.isfinite(a).all(-1)]=np.nan
def aggregate(a):
 out=[]
 for g in (1,2,3):
    x=a[regions==g];n=np.isfinite(x[:,:,0]).sum(0)
    out.append(np.nansum(x,0)/np.where(n>=.75*len(x),n,np.nan)[:,None])
 return np.stack(out)
y=aggregate(a)
np.testing.assert_allclose(y,np.load(p/'regional.npz')['y'],rtol=1e-7,equal_nan=True)
a[flat]=np.nan
clean=aggregate(a)
print('paired values agree. flatline flags',flat[:,:43824].sum(),'extra missing region hours',np.isnan(clean[:,:,0]).sum()-np.isnan(y[:,:,0]).sum())
np.savez_compressed(p/'regional_checked.npz',y=clean,dates=np.array(dates),weights=np.bincount(regions)[1:])
