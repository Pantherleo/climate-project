from study import *
import sys
folder=d/'extended';folder.mkdir(exist_ok=True)
Y=np.load(out/'inputs.npy')
dates=pd.date_range('2019-01-01',periods=65712,freq='h')
assert Y.shape==(4,len(dates),2)
np.testing.assert_allclose(Y[3],np.average(Y[:3],0,weights=[4,16,13]),atol=1e-9)
def arrays(i,h):
 y=Y[i//2,:,i%2]
 s=pd.Series(y);v=s.ffill(limit=2)
 X=np.stack([v.shift(k).values for k in range(h+23,h-1,-1)],1)
 ok=np.isfinite(X).all(1)&np.isfinite(y)&s.shift(h).notna().values&s.shift(24).notna().values
 if h==24:ok&=dates.hour==0
 idx=np.where(ok)[0]
 assert np.array_equal(X[idx,-1],y[idx-h])
 assert np.array_equal(X[idx,0],v.values[idx-h-23])
 tr=idx[dates.year[idx]<2022];tune=idx[dates.year[idx]==2022]
 fit=idx[dates.year[idx]<2024];val=idx[dates.year[idx]>=2024]
 assert tr.max()<tune.min() and fit.max()<val.min()
 assert len(tune)>100 and len(fit)>800
 return y,X,tr,tune,fit,val
def save(name,**args):
 tmp=folder/(name+'.part')
 with tmp.open('wb') as f:np.savez_compressed(f,**args)
 tmp.replace(folder/(name+'.npz'))
def notify(msg):
 print(msg,flush=True)
 with open('LIVE_TRAINING.txt','a',encoding='utf8') as f:f.write('\n'+time.strftime('%H:%M:%S')+'  '+msg+'\n')
