import os
for v in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']:os.environ[v]='1'
from pathlib import Path
import numpy as np,pandas as pd,json,hashlib,time
os.chdir(Path(__file__).resolve().parents[1])
d=Path(Path('reports/runs/delhi_local/status.txt').read_text().splitlines()[0])
out=d/'independent';out.mkdir(exist_ok=True)
tags=[r+'_'+p for r in ['R1','R2','R3','Delhi'] for p in ['PM25','PM10']]
families=[['ARIMA','HW','Prophet'],['RF','XGB'],['CNN','LSTM','BiLSTM','CNN_LSTM']]
models=sum(families,[])
def live(msg):
 print(msg,flush=True)
 with open('LIVE_TRAINING.txt','a') as f:f.write('\n'+time.strftime('%H:%M:%S')+'  '+msg+'\n')
def frozen():
 p=out/'locked.json'
 assert hashlib.sha256(p.read_bytes()).hexdigest()==(out/'locked.sha256').read_text()
 return json.loads(p.read_text())
