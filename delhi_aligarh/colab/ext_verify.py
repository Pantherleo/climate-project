from ext_common import *
import torch
from torch import nn
torch.set_num_threads(1)
src=(d/'training.py.txt').read_text(encoding='utf8')
exec('def make(kind):\n'+src[src.index('    conv='):src.index('    net=Model()')]+'    return Model()')
rows=[]
def verify(modelpath,m,x,ref):
 ck=torch.load(modelpath,map_location='cpu',weights_only=True)
 assert ck['kind']==m and np.isfinite(ck['sd']) and ck['sd']>0
 net=make(m);net.load_state_dict(ck['state']);net.eval()
 T=torch.tensor((x-ck['mean'])/ck['sd'],dtype=torch.float32)[:,:,None]
 with torch.no_grad():pred=torch.cat([net(q) for q in T.split(512)]).numpy()*ck['sd']+ck['mean']
 np.testing.assert_allclose(pred,ref,rtol=1e-5,atol=.001)
 return ck,float(np.max(abs(pred-ref)))
for h in [24,1]:
 for i,tag in enumerate(tags):
    y,X,tr,tune,fit,va=arrays(i,h)
    if h==1:fit=fit[fit%23==0]
    for m in families[2]:
        base=f'h{h}_{tag}_{m}'
        z=np.load(folder/(base+'.npz'))
        assert np.array_equal(z['positions'],va)
        assert z['pred'].shape==(3,len(va)) and np.isfinite(z['pred']).all()
        assert np.argmin(z['history'])+1==z['epochs']
        for j,seed in enumerate([42,43,44]):
            ck,err=verify(folder/(base+'_'+str(seed)+'.pt'),m,X[va],z['pred'][j])
            assert ck['seed']==seed and ck['epoch']==z['epochs']
            np.testing.assert_allclose([ck['mean'],ck['sd']],[y[fit].mean(),y[fit].std()])
            rows.append([h,tag,m,seed,ck['epoch'],len(fit),len(va),err])
    notify(f'{h}h {tag} | reloaded and verified all 12 neural checkpoints')
pd.DataFrame(rows,columns='lead series model seed epochs fit_n replay_n max_error'.split()).to_csv(folder/'replay.csv',index=False)
