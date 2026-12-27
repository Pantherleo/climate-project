from pathlib import Path
import hashlib,os,json,re,sys
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def runfolder(code):
 run=os.environ.get('ALIGARH_RUN','')
 if not re.fullmatch('[a-zA-Z0-9_-]{1,60}',run):raise RuntimeError('Set ALIGARH_RUN to a fresh identifier')
 parent=code.parent/'aligarh_512'
 sources=list(code.glob('*.py'))+[parent/n for n in ['prepare.py','neural.py','summary.csv','R.csv','C.csv','Mean.csv']]
 for name in ('predictions.csv','choice.json'):sources.extend(parent.glob('*/'+name))
 hashes={str(p.relative_to(code.parent)):digest(p) for p in sources}
 folder=code/'runs'/run
 marker=folder/'inputs.json'
 if not folder.exists():
  folder.mkdir(parents=True,exist_ok=False)
  with marker.open('x') as f:json.dump(hashes,f,sort_keys=True)
 if not marker.exists() or json.loads(marker.read_text())!=hashes:raise RuntimeError('Changed code or inputs. Start a new run.')
 return folder
def paths(folder,tag,part):
 if part=='nn':
  return [folder/'nn.csv']+[folder/f'{net}_{seed}.pt' for net in ['LSTM','BiLSTM','CNN','CNN_LSTM','ConvLSTM2D'] for seed in [42,43,44]]
 if part!='base':raise ValueError(part)
 return [folder/(tag+'_'+suffix) for suffix in ['base.csv','RF.joblib','XGB.joblib','ARIMA.npy','HW.npy','prophet.json']]
def record(folder,tag,part,n):
 files=paths(folder,tag,part)
 if not all(p.is_file() and p.stat().st_size for p in files):raise RuntimeError('Incomplete fold. Use a new run identifier.')
 return dict(tag=tag,n=int(n),fold=folder.name,inputs=digest(folder.parents[1]/'inputs.json'),files={p.name:digest(p) for p in files})
def seal(folder,tag,part,n):
 data=record(folder,tag,part,n)
 with (folder/(part+'.json')).open('x') as f:json.dump(data,f)
def verify(folder,tag,part,n):
 meta=folder/(part+'.json')
 if not meta.exists():
  if any(p.exists() for p in paths(folder,tag,part)):raise RuntimeError('Unverified outputs. Use a new run identifier.')
  return False
 if json.loads(meta.read_text())!=record(folder,tag,part,n):raise RuntimeError('Stale or altered fold. Use a new run identifier.')
 return True
