"""Independent reconciliation from the original station CSV through forecast targets."""
from pathlib import Path
import csv,datetime as dt,collections,math,gzip,numpy as np
root=Path(__file__).resolve().parents[1]
out=root/'colab/regions'
data=root/'data/delhi_pm'
run=root/(root/'reports/runs/delhi_local/status.txt').read_text().splitlines()[0]
rows=list(csv.DictReader(open(out/'stations.csv')))
sites={x['station_id']:int(x['region']) for x in rows}
master={x['station_id']:x for x in csv.DictReader(open(data/'stations.csv')) if x['top33']=='1'}
assert len(rows)==len(sites)==33 and sites.keys()==master.keys()
for x in rows:
 m=master[x['station_id']]
 assert all(float(x[k])==float(m[k]) for k in ['latitude','longitude'])
assert collections.Counter(sites.values())=={1:4,2:16,3:13}
z=np.load(root/'colab/regional_checked.npz')
hours=z['dates'].tolist()
assert hours==[str(dt.datetime(2019,1,1)+dt.timedelta(hours=h)) for h in range(52608)]
idx=dict(zip(hours,range(len(hours))))
values=np.zeros((3,len(hours),2))
counts=np.zeros((3,len(hours)),int)
last={};streak={};seen=collections.Counter()
with open(data/'top33_hourly.csv') as f:
 next(f)
 for line in f:
    sid,t,a,b,_=line.split(',')
    if t>hours[-1]:continue
    h=idx[t];g=sites[sid]-1
    assert h==seen[sid]
    seen[sid]+=1
    x=float(a) if a else None;y=float(b) if b else None
    for j,v in enumerate([x,y]):
        key=(sid,j)
        streak[key]=streak.get(key,0)+1 if v is not None and last.get(key)==v else 1
        last[key]=v
    if x is None or y is None or max(streak[sid,0],streak[sid,1])>=24:continue
    values[g,h,0]+=x;values[g,h,1]+=y;counts[g,h]+=1
assert seen==collections.Counter({s:52608 for s in sites})
for g,minimum in enumerate([3,12,10]):
 values[g]/=np.where(counts[g]>=minimum,counts[g],np.nan)[:,None]
np.testing.assert_allclose(values,z['y'],atol=1e-9,rtol=0,equal_nan=True)
city=(4*values[0]+16*values[1]+13*values[2])/33
with gzip.open(out/'hourly_audit.csv.gz','wt',newline='') as f:
 w=csv.writer(f);w.writerow(['IST','n_R1','n_R2','n_R3']+[g+'_'+k for g in ['R1','R2','R3','Delhi'] for k in ['PM25','PM10']])
 for h,t in enumerate(hours):
    w.writerow([t,*counts[:,h],*[round(v,6) if math.isfinite(v) else '' for v in [*values[:,h,:].flatten(),*city[h]]]])
with open(out/'regional_checks.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['series','available_train','available_2024','scored_2024','max_abs_difference'])
 for label,m in zip(['R1','R2','R3','Delhi'],[*values,city]):
    for j,k in enumerate(['PM25','PM10']):
        key=label+'_'+k
        y=m[:,j]
        ref=list(csv.DictReader(open(run/(key+'.csv'))))
        forward=y.copy()
        for h in range(2,len(y)):
            if not math.isfinite(y[h]):forward[h]=y[h-1] if math.isfinite(y[h-1]) else y[h-2]
        expected=[h for h in range(43824,len(hours)) if np.isfinite(y[[h,h-1,h-24]]).all() and np.isfinite(forward[h-24:h]).all()]
        assert [idx[x['time']] for x in ref]==expected
        diff=max(abs(float(row[field])-y[h-lag]) for h,row in zip(expected,ref) for field,lag in [('actual',0),('persistence',1),('seasonal',24)])
        assert diff<1e-9
        w.writerow([key,np.isfinite(y[:43824]).sum(),np.isfinite(y[43824:]).sum(),len(expected),diff])
print('All regional and city series reconciled')
