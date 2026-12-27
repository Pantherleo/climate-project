from pathlib import Path
import numpy as np,pandas as pd,time,json,shutil
from statsmodels.tsa.statespace.sarimax import SARIMAX
root=Path('reports/runs/delhi_local')
d=Path((root/'status.txt').read_text().splitlines()[0])
a=np.load('colab/regional_checked.npz')
y=a['y'];y=np.concatenate([y,np.average(y,axis=0,weights=a['weights'])[None]])
dates=pd.to_datetime(a['dates'])
for err in sorted(d.glob('*_ARIMA.error')):
    assert 'did not converge' in err.read_text()
    start=time.time()
    region,pm,_=err.stem.split('_')
    val=y[['R1','R2','R3','Delhi'].index(region),:,['PM25','PM10'].index(pm)]
    frame=pd.read_csv(d/(region+'_'+pm+'.csv'))
    pos=dates.get_indexer(pd.to_datetime(frame.time))
    assert pos.min()>=43824
    np.testing.assert_allclose(val[pos],frame.actual)
    scale=np.nanstd(val[:43824])
    def model(x):return SARIMAX(x,order=(5,1,0),enforce_stationarity=False)
    for method in ['lbfgs','bfgs','powell']:
        fit=model(val[:43824]/scale).fit(method=method,disp=False,maxiter=200,low_memory=True)
        if fit.mle_retvals['converged'] and np.isfinite(fit.params).all():break
    else:print('failed',err,flush=True);continue
    params=fit.params.copy();params[-1]*=scale**2
    pred=model(val).filter(params,cov_type='none').forecasts[0,pos]
    scaled=model(val/scale).filter(fit.params,cov_type='none').forecasts[0,pos]*scale
    np.testing.assert_allclose(pred,scaled,atol=.001,rtol=.0001)
    assert np.isfinite(pred).all()
    sel=frame.phase=='selection'
    rmse=np.sqrt(np.mean((pred[sel]-val[pos][sel])**2))
    err.with_suffix('.model').write_text(json.dumps(params.tolist()))
    with open(err.with_suffix('.tmp'),'wb') as f:np.savez(f,pred=pred,positions=pos,history_or_params=params,rmse=rmse,seconds=time.time()-start,scale=scale,optimizer=method)
    err.with_suffix('.tmp').replace(err.with_suffix('.npz'))
    err.replace(err.with_suffix('.original_failure'))
    print(region,pm,method,rmse,flush=True)
