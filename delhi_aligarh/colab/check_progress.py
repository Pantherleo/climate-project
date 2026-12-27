"""Read completed checkpoints without participating in training."""
from pathlib import Path
import csv,numpy as np
root=Path(__file__).resolve().parents[1]
folder=root/(root/'reports/runs/delhi_local/status.txt').read_text().splitlines()[0]
rows=[]
for f in sorted(folder.glob('*.npz')):
    region,pm,kind=f.stem.split('_',2)
    data=list(csv.DictReader(open(folder/(region+'_'+pm+'.csv'))))
    b=[v for v in data if v['phase']=='selection']
    with np.load(f) as v:
        assert len(v['pred'])==len(data) and np.isfinite(v['pred']).all()
        assert f.with_suffix('.model').stat().st_size>0
        dates=np.datetime64('2019-01-01T00')+v['positions'].astype('timedelta64[h]')
        assert np.array_equal(dates,np.array([x['time'] for x in data],dtype='datetime64[h]'))
        y=np.array([float(x['actual']) for x in b])
        pred=v['pred'][:len(b)]
        rmse=lambda a:np.sqrt(np.mean((y-a)**2))
        assert np.isclose(rmse(pred),v['rmse'])
        rows.append([region,pm,kind,len(b),rmse(pred),rmse([float(x['persistence']) for x in b]),float(v['seconds'])])
with open(folder/'progress.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['region','pollutant','model','n_selection','rmse','persistence_rmse','seconds']);w.writerows(rows)
print(len(rows),'of 72 verified',sorted(set(x[2] for x in rows)),'errors:',[f.name for f in folder.glob('*.error')])
