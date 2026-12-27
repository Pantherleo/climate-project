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
archive=np.load(io.BytesIO(blob))
Y=archive['y'].astype(float)
assert Y.shape==(3,52608,2)
Y=np.concatenate([Y,np.average(Y,axis=0,weights=[4,16,13])[None]])
dest=Path('delhi_checked_RUNID');dest.mkdir(exist_ok=True)
dates=pd.date_range('2019-01-01',periods=52608,freq='h')
assert np.array_equal(dates, pd.to_datetime(archive['dates']))
assert archive['weights'].tolist()==[4,16,13]
N=43824
torch.set_num_threads(2)
device='cuda' if torch.cuda.is_available() else 'cpu'
print('Ready',Y.shape,device,flush=True)
# %%
def neural(kind,X,y,V,b,seed=42,epochs=50):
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
    assert sd>0 and len(b)>0
    for epoch in range(epochs):
        net.train()
        for ids in torch.randperm(len(t),device=device).split(128):
            opt.zero_grad();loss=(net(x[ids])-t[ids]).square().mean();loss.backward();opt.step()
        net.eval()
        with torch.no_grad():pred=torch.cat([net(q) for q in v[:len(b)].split(512)]).cpu().numpy()*sd+mu
        score=np.mean((pred-b)**2)**.5
        if not np.isfinite(score):raise ValueError('Nonfinite validation loss')
        history.append(score)
        if score<best:
            best=score;stale=0
            state={key:param.detach().clone() for key,param in net.state_dict().items()}
        else:stale+=1
        if stale>=5:break
    net.load_state_dict(state)
    net.eval()
    if globals().get('checkpoint') is not None:
        checkpoint('torch',dict(state=state,mean=float(mu),sd=float(sd),kind=kind,epoch=int(np.argmin(history))+1))
    with torch.no_grad():output=torch.cat([net(q) for q in v.split(512)]).cpu().numpy()*sd+mu
    return output,history
def forecast(kind,y,tr,va,X,t,V,b,cutoff=N):
    if kind in ['CNN','LSTM','BiLSTM','CNN_LSTM']:return neural(kind,X,t,V,b)
    if kind in ['RF','XGB']:
        model=RandomForestRegressor(n_estimators=100,max_depth=14,min_samples_leaf=3,n_jobs=2,random_state=42) if kind=='RF' else XGBRegressor(n_estimators=150,max_depth=5,learning_rate=.05,n_jobs=2,random_state=42)
        model.fit(X,t)
        if globals().get('checkpoint') is not None:checkpoint('tree',model)
        return model.predict(V),[]
    if kind=='Prophet':
        # Lagged Prophet, so each forecast uses the same latest observed hour.
        model=Prophet(yearly_seasonality=True,weekly_seasonality=True,daily_seasonality=True,uncertainty_samples=0)
        model.add_regressor('lag1')
        model.add_regressor('lag24')
        def design(rows):
            assert rows.min()>=24
            return pd.DataFrame(dict(ds=dates[rows],lag1=y[rows-1],lag24=y[rows-24]))
        assert tr.max()<cutoff<=va.min()
        model.fit(design(tr).assign(y=y[tr]),seed=42)
        if globals().get('checkpoint') is not None:
            from prophet.serialize import model_to_json
            checkpoint('prophet',model_to_json(model))
        return model.predict(design(va))['yhat'].values,[]
    def build(a):
        if kind=='ARIMA':return SARIMAX(a,order=(5,1,0),enforce_stationarity=False)
        assert kind=='HW' and cutoff>=168
        # Fixed initial seasonal cycle estimated only from the first training week.
        profile=np.nanmean(y[:168].reshape(7,24),axis=0)
        assert np.isfinite(profile).all()
        return ExponentialSmoothing(a,trend=True,damped_trend=True,seasonal=24,
            initialization_method='known',initial_level=profile.mean(),initial_trend=0.,
            initial_seasonal=(profile-profile.mean())[::-1].copy())
    fitted=build(y[:cutoff]).fit(disp=False,maxiter=80,low_memory=True)
    if not fitted.mle_retvals['converged'] or not np.isfinite(fitted.params).all():
        raise RuntimeError(kind+' did not converge')
    if globals().get('checkpoint') is not None:checkpoint('state',fitted.params)
    # One-step prediction precedes the update with the current measurement.
    return build(y).filter(fitted.params,cov_type='none').forecasts[0,va],list(fitted.params)
# %%
tasks={}
for i,region in enumerate(['R1','R2','R3','Delhi']):
    for j,pm in enumerate(['PM25','PM10']):
        y=Y[i,:,j]
        x=pd.Series(y).ffill(limit=2)
        A=np.stack([x.shift(k).values for k in range(24,0,-1)],1)
        lagged=pd.Series(y)
        ok=np.isfinite(A).all(1)&np.isfinite(y)&lagged.shift().notna().values&lagged.shift(24).notna().values
        tr=np.where(ok&(dates.year<2024))[0];va=np.where(ok&(dates.year==2024))[0]
        b=y[va[dates[va].month<=6]]
        name=region+'_'+pm
        tasks[name]=(y,tr,va,A[tr],y[tr],A[va],b)
        assert len(tr)>30000 and 0<len(b)<len(va) and tr.max()<N<=va.min()
        assert np.array_equal(A[va,-1],y[va-1])
        missing=lagged.isna().shift(1).rolling(24).sum().values
        pd.DataFrame(dict(time=dates[va],actual=y[va],persistence=y[va-1],seasonal=y[va-24],
            imputed_inputs=missing[va],phase=np.where(dates[va].month<=6,'selection','calibration'))).to_csv(dest/(name+'.csv'),index=False)
        print(name,len(tr),len(b),len(va)-len(b))
# %%
def preflight():
    y,tr,va,X,t,V,b=tasks['Delhi_PM25']
    cutoff=720
    rows=tr[tr<cutoff]
    trial=tr[(tr>=cutoff)&(tr<cutoff+168)]
    assert len(rows)>100 and len(trial)>12
    xx=X[tr<cutoff]
    vv=X[(tr>=cutoff)&(tr<cutoff+168)]
    for kind in ['ARIMA','HW','Prophet','RF','XGB','CNN','LSTM','BiLSTM','CNN_LSTM']:
        if kind in ['CNN','LSTM','BiLSTM','CNN_LSTM']:
            pred,_=neural(kind,xx,y[rows],vv,y[trial[:12]],epochs=2)
        else:
            pred,_=forecast(kind,y[:cutoff+168],rows,trial,xx,y[rows],vv,None,cutoff)
        assert pred.shape==trial.shape and np.isfinite(pred).all(),kind
        print('Preflight passed',kind)
verified=False
preflight()
verified=True
# %%
assert verified
print('Starting 72 fits',flush=True)
for kind in ['XGB','RF','CNN','ARIMA','Prophet','HW','LSTM','BiLSTM','CNN_LSTM']:
    for name,args in tasks.items():
        path=dest/(name+'_'+kind+'.npz')
        if path.exists():
            with np.load(path) as saved:
                if np.array_equal(saved['positions'],args[2]) and np.isfinite(saved['pred']).all():continue
        try:
            start=time.time();pred,hist=forecast(kind,*args)
            assert len(pred)==len(args[2]) and np.isfinite(pred).all()
            b=args[-1];rmse=np.mean((b-pred[:len(b)])**2)**.5
            tmp=path.with_suffix('.partial.npz')
            np.savez(tmp,pred=pred,positions=args[2],history_or_params=hist,rmse=rmse,seconds=time.time()-start)
            tmp.replace(path)
            path.with_suffix('.error').unlink(missing_ok=True)
            print(kind,name,round(rmse,3),round(time.time()-start,1),'s',flush=True)
        except Exception:
            (dest/(name+'_'+kind+'.error')).write_text(traceback.format_exc())
            print('FAILED',kind,name,traceback.format_exc()[-200:],flush=True)
            shutil.make_archive('delhi_checkpoint','zip',dest)
            raise
    shutil.make_archive('delhi_checkpoint','zip',dest)
    print('Completed family',kind,flush=True)
print('Finished',len(list(dest.glob('*.npz'))),'of 72')
files.download('delhi_checkpoint.zip')
