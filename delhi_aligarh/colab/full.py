from google.colab import files
import io,numpy as np,pandas as pd,time,torch,shutil,traceback,hashlib
from pathlib import Path
from torch import nn
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.statespace.exponential_smoothing import ExponentialSmoothing
from prophet import Prophet
blob=next(iter(files.upload().values()))
assert hashlib.sha256(blob).hexdigest()=='DIGEST'
Y=np.load(io.BytesIO(blob))['y'].astype(float)
assert Y.shape==(3,52608,2)
Y=np.concatenate([Y,np.average(Y,axis=0,weights=[4,16,13])[None]])
dest=Path('delhi_run');dest.mkdir(exist_ok=True)
dates=pd.date_range('2019-01-01',periods=52608,freq='h')
N=43824
torch.set_num_threads(2)
device='cuda' if torch.cuda.is_available() else 'cpu'
print('Ready',Y.shape,device,flush=True)
# %%
def neural(kind,X,y,V,b,seed=42):
    torch.manual_seed(seed)
    conv=kind in ['CNN','CNN_LSTM']
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            if conv:self.conv=nn.Sequential(nn.Conv1d(1,32,3),nn.ReLU(),nn.MaxPool1d(2))
            if kind!='CNN':self.rnn=nn.LSTM(32 if conv else 1,32,batch_first=True,bidirectional=kind=='BiLSTM')
            self.out=nn.Sequential(nn.Dropout(.2),nn.Linear(352 if kind=='CNN' else 64 if kind=='BiLSTM' else 32,1))
        def forward(self,x):
            if conv:x=self.conv(x.transpose(1,2)).transpose(1,2)
            if kind!='CNN':x=self.rnn(x)[1][0].transpose(0,1)
            return self.out(x.flatten(1)).flatten()
    net=Model().to(device);opt=torch.optim.Adam(net.parameters())
    mu,sd=y.mean(),y.std()
    T=lambda a:torch.tensor((a-mu)/sd,dtype=torch.float32,device=device)
    x,t,v=T(X)[:,:,None],T(y),T(V)[:,:,None]
    best=np.inf;history=[]
    for epoch in range(50):
        net.train()
        for ids in torch.randperm(len(t),device=device).split(128):
            opt.zero_grad();loss=(net(x[ids])-t[ids]).square().mean();loss.backward();opt.step()
        net.eval()
        with torch.no_grad():pred=torch.cat([net(q) for q in v.split(512)]).cpu().numpy()*sd+mu
        score=np.mean((pred[:len(b)]-b)**2)**.5
        history.append(score)
        if score<best:best=score;output=pred.copy();stale=0
        else:stale+=1
        if stale>=5:break
    return output,history
def forecast(kind,y,tr,va,X,t,V,b):
    if kind in ['CNN','LSTM','BiLSTM','CNN_LSTM']:return neural(kind,X,t,V,b)
    if kind in ['RF','XGB']:
        model=RandomForestRegressor(n_estimators=100,max_depth=14,min_samples_leaf=3,n_jobs=2,random_state=42) if kind=='RF' else XGBRegressor(n_estimators=150,max_depth=5,learning_rate=.05,n_jobs=2,random_state=42)
        return model.fit(X,t).predict(V),[]
    if kind=='Prophet':
        model=Prophet(yearly_seasonality=True,weekly_seasonality=True,daily_seasonality=True)
        model.fit(pd.DataFrame(dict(ds=dates[:N],y=y[:N])).dropna(),seed=42)
        return model.predict(pd.DataFrame(dict(ds=dates[va])))['yhat'].values,[]
    def build(a):
        if kind=='ARIMA':return SARIMAX(a,order=(5,1,0),enforce_stationarity=False)
        return ExponentialSmoothing(a,seasonal=24,initialization_method='estimated')
    params=build(y[:N]).fit(disp=False,maxiter=40,low_memory=True).params
    return build(y).filter(params).forecasts[0,va],[]
# %%
tasks={}
for i,region in enumerate(['R1','R2','R3','Delhi']):
    for j,pm in enumerate(['PM25','PM10']):
        y=Y[i,:,j]
        x=pd.Series(y).ffill(limit=2)
        A=np.stack([x.shift(k).values for k in range(24,0,-1)],1)
        ok=np.isfinite(A).all(1)&np.isfinite(y)&np.isfinite(np.roll(y,1))&np.isfinite(np.roll(y,24))
        tr=np.where(ok&(dates.year<2024))[0];va=np.where(ok&(dates.year==2024))[0]
        b=y[va[dates[va].month<=6]]
        name=region+'_'+pm
        tasks[name]=(y,tr,va,A[tr],y[tr],A[va],b)
        pd.DataFrame(dict(time=dates[va],actual=y[va],persistence=y[va-1],seasonal=y[va-24])).to_csv(dest/(name+'.csv'),index=False)
print('Starting 72 fits',flush=True)
for kind in ['XGB','RF','CNN','ARIMA','Prophet','HW','LSTM','BiLSTM','CNN_LSTM']:
    for name,args in tasks.items():
        path=dest/(name+'_'+kind+'.npz')
        if path.exists():continue
        try:
            start=time.time();pred,hist=forecast(kind,*args)
            assert len(pred)==len(args[2]) and np.isfinite(pred).all()
            b=args[-1];rmse=np.mean((b-pred[:len(b)])**2)**.5
            np.savez(path,pred=pred,history=hist,rmse=rmse,seconds=time.time()-start)
            print(kind,name,round(rmse,3),round(time.time()-start,1),'s',flush=True)
        except Exception:
            (dest/(name+'_'+kind+'.error')).write_text(traceback.format_exc())
            print('FAILED',kind,name,traceback.format_exc()[-200:],flush=True)
    shutil.make_archive('delhi_checkpoint','zip',dest)
print('Finished',len(list(dest.glob('*.npz'))),'of 72')
files.download('delhi_checkpoint.zip')
