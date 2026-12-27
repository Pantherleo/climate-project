from ext_common import *
import torch
from torch import nn
torch.set_num_threads(1)
src=(d/'training.py.txt').read_text(encoding='utf8')
exec('def make(kind):\n'+src[src.index('    conv='):src.index('    net=Model()')]+'    return Model()')
rows=[]
for i,tag in enumerate(tags):
 y,X,tr,tune,fit,va=arrays(i,1)
 kind=min(families[2],key=lambda k:float(np.load(d/(tag+'_'+k+'.npz'))['rmse']))
 test=va[dates[va].year>=2025]
 sel=dates[va]<'2024-07-01'
 orig=pd.read_csv(out/(tag+'_forecasts.csv.gz'))
 assert np.array_equal(pd.to_datetime(orig.time).values,dates[test].values)
 frame=pd.DataFrame(dict(target_IST=dates[test],actual=y[test]))
 for seed in [42,43,44]:
    key=tag+'_'+kind
    base=folder/f'repeat_{key}_{seed}'
    if seed==42:
        z=np.load(d/(key+'.npz'));ckpt=d/(key+'.model')
        pred=np.r_[z['pred'],orig[kind].values];hist=z['history_or_params']
    else:
        z=np.load(base.with_suffix('.npz'));ckpt=base.with_suffix('.pt')
        pred=z['pred'];hist=z['history']
        assert np.array_equal(z['positions'],va)
    ck=torch.load(ckpt,map_location='cpu',weights_only=True)
    assert ck['kind']==kind and ck['epoch']==np.argmin(hist)+1
    np.testing.assert_allclose([ck['mean'],ck['sd']],[y[fit].mean(),y[fit].std()])
    net=make(kind);net.load_state_dict(ck['state']);net.eval()
    T=torch.tensor((X[va]-ck['mean'])/ck['sd'],dtype=torch.float32)[:,:,None]
    with torch.no_grad():rp=torch.cat([net(q) for q in T.split(512)]).numpy()*ck['sd']+ck['mean']
    np.testing.assert_allclose(rp,pred,atol=.001,rtol=1e-5)
    np.testing.assert_allclose(np.sqrt(np.mean((pred[sel]-y[va[sel]])**2)),min(hist),rtol=1e-5)
    v=pred[dates[va].year>=2025];frame[str(seed)]=v
    e=v-y[test]
    rows.append([tag,kind,seed,ck['epoch'],len(test),np.sqrt(np.mean(e**2)),np.mean(abs(e)),1-np.mean(e**2)/np.var(y[test]),max(abs(rp-pred))])
 frame.to_csv(folder/(tag+'_full_repeat.csv.gz'),index=False)
f=pd.DataFrame(rows,columns='series model seed epoch hours RMSE MAE R2 max_replay_error'.split())
f.to_csv(folder/'original_repeats.csv',index=False)
summary=f.groupby(['series','model']).RMSE.agg(['mean','std','min','max'])
notify('Verified 24 full hourly checkpoints including original seed 42. Test RMSE across 3 seeds\n'+summary.round(4).to_string())
