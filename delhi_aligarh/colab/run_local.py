"""Run the checked notebook's model functions in the two existing local environments."""
import os,sys,time,io,hashlib,subprocess,traceback,json
from pathlib import Path
os.chdir(Path(__file__).resolve().parents[1])
for var in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[var]='2'
root=Path('reports/runs/delhi_local')
root.mkdir(parents=True,exist_ok=True)
src=Path('colab/training_v2.py').read_text(encoding='utf-8-sig')
blob=Path('colab/regional_checked.npz').read_bytes()
digest=hashlib.sha256(blob).hexdigest()
assert digest=='bc87b99461a4ca61d37895f732b2c8e41753999961d1f047af98d7cb4e5f01f0'
dest=root/hashlib.sha256(src.encode()+blob).hexdigest()[:12]
dest.mkdir(exist_ok=True)
envs={'stats':'tfenv','neural':'chess'}
def cmd(mode,script):
    return ['D:/Anacondaa/envs/'+envs[mode]+'/python.exe','-u','colab/'+script+'.py',mode]
def progress(msg):
    print(time.strftime('%Y-%m-%d %H:%M:%S'),msg,flush=True)
    tmp=root/'status.tmp'
    tmp.write_text(str(dest)+'\n'+time.ctime()+'  '+msg+'\n')
    tmp.replace(root/'status.txt')
if len(sys.argv)==1:
    import msvcrt
    lock=open(root/'run.lock','a+b')
    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    try:
        for mode in envs:
            progress('Checking '+mode)
            subprocess.run(cmd(mode,'test_checked'),check=True)
        progress('All nine checks passed. Launching 72 fits.')
        (dest/'training.py.txt').write_text(src,encoding='utf8')
        workers=[subprocess.Popen(cmd(mode,'run_local')) for mode in envs]
        codes=[w.wait() for w in workers]
        n=len(list(dest.glob('*.npz')))
        progress(f'{n}/72 completed. Worker exit codes {codes}')
        sys.exit(int(n!=72 or any(codes)))
    except Exception:
        progress('Launch failed. See training.log')
        raise
import numpy as np,pandas as pd
mode=sys.argv[1]
if mode=='stats':
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from statsmodels.tsa.statespace.exponential_smoothing import ExponentialSmoothing
    from prophet import Prophet
    from sklearn.ensemble import RandomForestRegressor
    from xgboost import XGBRegressor
    kinds=['XGB','RF','ARIMA','Prophet','HW']
else:
    import torch
    from torch import nn
    torch.set_num_threads(2)
    device='cpu'
    kinds=['CNN','LSTM','BiLSTM','CNN_LSTM']
header,models,prepare,gate,batch=src.replace('DIGEST',digest).split('# %%')
exec(header[header.index('assert hashlib'):header.index('dest=Path')])
exec(header[header.index('dates=pd.date_range'):header.index('torch.set_num_threads')])
exec(models)
if mode=='neural':prepare=prepare.replace("dest/(name+'.csv')","None")
exec(prepare)
def checkpoint(fmt,obj):
    tmp=base.with_suffix('.model.tmp')
    if fmt=='torch':torch.save(obj,tmp)
    elif fmt=='tree':
        import joblib
        joblib.dump(obj,tmp,compress=1)
    elif fmt=='state':tmp.write_text(json.dumps(obj.tolist()))
    else:tmp.write_text(obj,encoding='utf8')
    tmp.replace(base.with_suffix('.model'))
for kind in kinds:
 for name,args in tasks.items():
    base=dest/(name+'_'+kind)
    path=base.with_suffix('.npz')
    if path.exists() and base.with_suffix('.model').exists():
        with np.load(path) as old:
            if np.array_equal(old['positions'],args[2]) and np.isfinite(old['pred']).all():continue
    try:
        print(time.ctime(),'Fitting',base.name,flush=True)
        start=time.time()
        pred,hist=forecast(kind,*args)
        assert pred.shape==args[2].shape and np.isfinite(pred).all()
        b=args[-1];rmse=np.mean((pred[:len(b)]-b)**2)**.5
        tmp=base.with_suffix('.tmp')
        with open(tmp,'wb') as f:np.savez(f,pred=pred,positions=args[2],history_or_params=hist,rmse=rmse,seconds=time.time()-start)
        tmp.replace(path)
        base.with_suffix('.error').unlink(missing_ok=True)
        print(time.ctime(),'Saved',base.name,'RMSE',round(rmse,4),flush=True)
    except Exception:
        base.with_suffix('.error').write_text(traceback.format_exc(),encoding='utf8')
        traceback.print_exc()

