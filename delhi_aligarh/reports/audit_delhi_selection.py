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
import hashlib
assert hashlib.sha256((o/'locked.json').read_bytes()).hexdigest()==(o/'locked.sha256').read_text().strip()
assert hashlib.sha256((e/'frozen.json').read_bytes()).hexdigest()==(e/'sha256.txt').read_text().strip()
lock=json.loads((o/'locked.json').read_text());extra=json.loads((e/'frozen.json').read_text())
families=[['ARIMA','HW','Prophet'],['RF','XGB'],['CNN','LSTM','BiLSTM','CNN_LSTM']]
for t,h,y,pos,X,f in datasets():
 a=pos[(pos>=43824)&(pos<52608)]
 val=pd.DataFrame(index=dates[a])
 for m in sum(families,[]):
  if h==1:
   z=np.load(d/f'{t}_{m}.npz')
   np.testing.assert_array_equal(z['positions'],a)
   val[m]=z['pred']
  elif m not in families[2]:
   z=np.load(e/(t+'_prophet.npz' if m=='Prophet' else f'h24_{t}_stats.npz'))
   np.testing.assert_array_equal(z['positions'][:len(a)],a)
   val[m]=z['pred' if m=='Prophet' else m][:len(a)]
 if h==1:
  s=val.index.month<=6
  loss=((val.iloc[s].values-y[a[s],None])**2).mean(0)
  best=lambda ms:min(ms,key=lambda m:loss[val.columns.get_loc(m)])
  rec=lock[t]
  assert best(val.columns)==rec['single']
  assert [best(g) for g in families]==rec['ensembles']['E8']['models']
  def mse(item):return np.mean((val.loc[~s,item['models']].values@item['weights']['bayes']-y[a[~s]])**2)
  assert min(rec['ensembles'],key=lambda k:mse(rec['ensembles'][k]))==rec['chosen']
 hist={}
 for m in families[2]:
  z=np.load(e/f'h{h}_{t}_{m}.npz')
  np.testing.assert_array_equal(z['positions'][:len(a)],a)
  val[m]=z['pred'][:,:len(a)].mean(0)
  hist[m]=min(z['history'])
 rec=extra[f'{h}_{t}']
 assert rec['sets']['E8']['models']==['HW','XGB',min(hist,key=hist.get)]
 mo=val.index.month
 for method in ['pooled','robust']:
  L={}
  for k,item in rec['sets'].items():
   w=np.array(item[method]['weights'])
   assert min(w)>=0 and np.isclose(sum(w),1)
   err=(val[item['models']].values@w-y[a])**2
   L[k]=np.sqrt(err.mean() if method=='pooled' else max(err[mo.isin(u)].mean() for u in [[12,1,2],[3,4,5],[6,7,8,9],[10,11]]))
   np.testing.assert_allclose(L[k],item[method]['loss'])
  assert min(L,key=L.get)==rec[method]
print('8 primary and 32 follow-up selections reproduced from 2024 alone')
