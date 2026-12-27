"""Short CPU checks only. Run from repo root with either stats or neural."""
import sys, tempfile, numpy as np, pandas as pd,time,hashlib,io
from pathlib import Path
src=Path('colab/training_v2.py').read_text(encoding='utf-8-sig')
mode=sys.argv[1]
blob=Path('colab/regional_checked.npz').read_bytes()
src=src.replace('DIGEST',hashlib.sha256(blob).hexdigest())
header,models,prepare,gate,batch=src.split('# %%')
if mode=='stats':
 from statsmodels.tsa.statespace.sarimax import SARIMAX
 from statsmodels.tsa.statespace.exponential_smoothing import ExponentialSmoothing
 from prophet import Prophet
 from sklearn.ensemble import RandomForestRegressor
 from xgboost import XGBRegressor
else:
 import torch
 from torch import nn
 torch.set_num_threads(2)
device='cpu'
with tempfile.TemporaryDirectory() as tdir:
 exec(header[header.index('assert hashlib'):header.index('torch.set_num_threads')].replace("dest=Path(","dest=Path(tdir)/Path("))
 exec(models)
 exec(prepare)
 for name,(y,tr,va,X,t,V,b) in tasks.items():
    for rows,mat in [(tr,X),(va,V)]:
        assert np.array_equal(mat[:,-1],y[rows-1])
        assert np.array_equal(mat[:,0],y[rows-24])
        assert np.isfinite(mat).all()
    assert np.isfinite(np.nanmean(y[:168].reshape(7,24),0)).all()
 y,tr,va,X,t,V,b=tasks['Delhi_PM25']
 if mode=='stats':
    print('old HW initial values finite?',np.isfinite(ExponentialSmoothing(y[:N],seasonal=24).start_params).all())
    gate=gate.replace("'XGB','CNN','LSTM','BiLSTM','CNN_LSTM'","'XGB'")
    for kind in ['HW','ARIMA']:
        trial=np.arange(720,792)
        def go(v):return forecast(kind,v[:792],None,trial,None,None,None,None,720)[0]
        changed=y.copy();changed[730:]+=50
        original=go(y);other=go(changed)
        np.testing.assert_allclose(original[:11],other[:11],atol=1e-6)
        assert not np.allclose(original[11:],other[11:])
        print(kind,'information boundary passed')
 else:
    gate=gate.replace("'ARIMA','HW','Prophet','RF','XGB',","")
    for kind in ['LSTM','BiLSTM','CNN','CNN_LSTM']:
        pred,h=neural(kind,X[:256],t[:256],V[:64],b[:32],epochs=2)
        np.testing.assert_allclose(np.mean((pred[:32]-b[:32])**2)**.5,min(h),rtol=1e-5)
 exec(gate)
