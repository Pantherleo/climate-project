from windows import *
from neural import Model,torch
count=0;dev=0
for tag,k,p,tr,x,z in inputs():
 for name in ['LSTM','BiLSTM','CNN','CNN_LSTM','ConvLSTM2D']:
  vs=[]
  for seed in [42,43,44]:
   path=p/f'{name}_{seed}.pt' if k else p/'checkpoints'/f'{tag}_{name}_{seed}.pt'
   state=torch.load(path,weights_only=True)
   np.testing.assert_allclose([tr.mean(),tr.std(ddof=0)],[state['mu'],state['sd']])
   if k:assert len(tr)==state['n'] and state['epochs']==25
   net=Model(name);net.load_state_dict(state['state']);net.eval()
   with torch.no_grad():v=net(torch.tensor((x-tr.mean())/tr.std(ddof=0),dtype=torch.float32)).numpy()*tr.std(ddof=0)+tr.mean()
   vs.append(v);count+=1;dev=max(dev,abs(v-z[name+str(seed)]).max())
  np.testing.assert_allclose(np.mean(vs,0),z[name],atol=.0001)
assert dev<.0001
print(count,dev)
