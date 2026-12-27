from pathlib import Path
import numpy as np,pandas as pd,sys,json,hashlib,os
code=Path(__file__).resolve().parent
from guard import runfolder,seal,verify
o=runfolder(code)
prior=code.parent/'aligarh_512'
sys.path.insert(0,str(prior))
from prepare import load,tags,nets,log as prevlog
def log(msg):prevlog('CV | '+msg)
def folds(tag):
 d,y,X,*_=load(tag)
 edges=[sum(d.date<pd.Timestamp(v)) for v in ['2022-07-01','2022-10-01','2023-01-01','2023-04-01','2023-07-01']]+[len(d)]
 assert edges[:5]==[104,128,163,187,211],edges
 for k,(n,end) in enumerate(zip(edges,edges[1:]),1):
  assert d.date.iloc[n-1]<d.date.iloc[n]
  f=o/tag/str(k);f.mkdir(parents=True,exist_ok=True)
  yield k,f,d.iloc[:end],y[:end],X[:end-14],n
models=['ARIMA','HW','Prophet','RF','XGB']+nets

