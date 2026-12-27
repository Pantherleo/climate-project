import os
for n in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[n]='1'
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

p=Path('reports/delhi_sensitivity')
Z=np.load(p/'sensitivity_inputs.npy')
def runs():
 for t,h,y,pos,X,f in datasets():
  i,j=t.split('_');z=Z[['R1','R2','R3','Delhi'].index(i),:,int(j=='PM10')]
  pos2,V=windows(z,h);assert np.array_equal(pos2,pos)
  sel=pos>=52608
  yield t,h,y,z,pos[sel],X[sel],V[sel],f
import torch
from torch import nn
torch.set_num_threads(2)
src=(d/'training.py.txt').read_text(encoding='utf8')
assert src==Path('colab/training_v2.py').read_text(encoding='utf-8-sig')
exec('def make(kind):\n'+src[src.index('    conv='):src.index('    net=Model()')]+'    return Model()')
for t,h,y,z,pos,X,V,f in runs():
 out={}
 changed=(X!=V).any(1)
 for k in ['CNN','LSTM','BiLSTM','CNN_LSTM']:
  out[k]=f[k].values.copy()
  preds=[]
  if changed.any():
   for path in ([d/f'{t}_{k}.model'] if h==1 else [e/f'h24_{t}_{k}_{seed}.pt' for seed in [42,43,44]]):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    net=make(k);net.load_state_dict(ck['state']);net.eval()
    u=torch.tensor((V[changed]-ck['mean'])/ck['sd'],dtype=torch.float32)[:,:,None]
    with torch.no_grad():preds.append(torch.cat([net(b) for b in u.split(512)]).numpy()*ck['sd']+ck['mean'])
   out[k][changed]=np.mean(preds,0)
 np.savez(p/f'{t}_{h}_nn.npz',pos=pos,**out)
 print(t,h,changed.sum(),flush=True)
