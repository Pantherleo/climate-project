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
import torch
from torch import nn
torch.set_num_threads(2)
src=(d/'training.py.txt').read_text(encoding='utf8')
assert src==Path('colab/training_v2.py').read_text(encoding='utf-8-sig')
exec('def make(kind):\n'+src[src.index('    conv='):src.index('    net=Model()')]+'    return Model()')
errors=[]
for t,h,y,pos,X,f in datasets():
 for k in ['CNN','LSTM','BiLSTM','CNN_LSTM']:
  jobs=[]
  if h==1:
   v=np.load(d/f'{t}_{k}.npz')
   jobs.append((d/f'{t}_{k}.model',y[pos[pos<43824]],np.argmin(v['history_or_params'])+1,np.r_[v['pred'],f[k]]))
  z=np.load(e/f'h{h}_{t}_{k}.npz')
  fit=pos[pos<43824]
  if h==1:fit=fit[fit%23==0]
  for j in range(3):jobs.append((e/f'h{h}_{t}_{k}_{42+j}.pt',y[fit],np.argmin(z['history'])+1,z['pred'][j]))
  for path,train,epoch,ref in jobs:
   ck=torch.load(path,map_location='cpu',weights_only=True)
   np.testing.assert_allclose([ck['mean'],ck['sd'],ck['epoch']],[train.mean(),train.std(),epoch])
   net=make(k);net.load_state_dict(ck['state']);net.eval()
   ix=np.unique(np.r_[np.arange(0,len(ref),max(1,len(ref)//100)),len(ref)-1])
   u=torch.tensor((X[pos>=43824][ix]-train.mean())/train.std(),dtype=torch.float32)[:,:,None]
   with torch.no_grad():pred=net(u).numpy()*train.std()+train.mean()
   np.testing.assert_allclose(pred,ref[ix],atol=.001,rtol=1e-5)
   errors.append(max(abs(pred-ref[ix])))
print('verified checkpoints',len(errors),'max abs sampled discrepancy',max(errors))
