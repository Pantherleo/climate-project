from ext_common import *
import torch
from torch import nn
torch.set_num_threads(1)
device='cpu'
src=(d/'training.py.txt').read_text(encoding='utf8')
exec(src.split('# %%')[1].split('def forecast')[0])
def checkpoint(fmt,obj):
 torch.save(obj,folder/(base+'.pt'))
for i,tag in enumerate(tags):
 if i%3!=int(sys.argv[1]):continue
 y,X,tr,tune,fit,va=arrays(i,1)
 kind=min(families[2],key=lambda k:float(np.load(d/(tag+'_'+k+'.npz'))['rmse']))
 b=y[va[dates[va]<'2024-07-01']]
 orig=pd.read_csv(out/(tag+'_forecasts.csv.gz'))
 test=va[dates[va].year>=2025]
 assert np.array_equal(pd.to_datetime(orig.time).values,dates[test].values)
 for seed in (43,44):
    base='repeat_'+tag+'_'+kind+'_'+str(seed)
    if (folder/(base+'.npz')).exists():continue
    pred,hist=neural(kind,X[fit],y[fit],X[va],b,seed)
    assert np.isfinite(pred).all()
    save(base,pred=pred,positions=va,history=hist)
    notify(base+' | original full hourly protocol saved')
