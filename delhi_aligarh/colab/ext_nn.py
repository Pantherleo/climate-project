from ext_common import *
import torch
from torch import nn
torch.set_num_threads(1)
device='cpu'
src=(d/'training.py.txt').read_text(encoding='utf8')
exec('def make(kind):\n'+src[src.index('    conv='):src.index('    net=Model()')]+'    return Model()')
def run(kind,tr,va,seed,epochs,select):
 torch.manual_seed(seed)
 model=make(kind);opt=torch.optim.Adam(model.parameters(),lr=.001)
 mu=y[tr].mean();sd=y[tr].std()
 x=torch.tensor((X[tr]-mu)/sd,dtype=torch.float32)[:,:,None]
 t=torch.tensor((y[tr]-mu)/sd,dtype=torch.float32)
 v=torch.tensor((X[va]-mu)/sd,dtype=torch.float32)[:,:,None]
 def predict():
    model.eval()
    with torch.no_grad():return torch.cat([model(q) for q in v.split(512)]).numpy()*sd+mu
 hist=[]
 for epoch in range(epochs):
    model.train()
    for j in torch.randperm(len(t)).split(128):
        opt.zero_grad();loss=(model(x[j])-t[j]).square().mean();loss.backward();opt.step()
    if select:
        pred=predict()
        hist.append(np.mean((pred-y[va])**2)**.5)
        assert np.isfinite(hist[-1])
        if epoch-np.argmin(hist)>=5:break
 if select:return hist
 pred=predict();assert np.isfinite(pred).all()
 torch.save(dict(state=model.state_dict(),mean=float(mu),sd=float(sd),epoch=epochs,kind=kind,seed=seed),folder/(base+'_'+str(seed)+'.pt'))
 return pred
h=int(sys.argv[1])
for i,tag in enumerate(tags):
 y,X,tr,tune,fit,va=arrays(i,h)
 # Stratified rotating issuance hour for the auxiliary one-hour seasonal study.
 if h==1:
    tr=tr[tr%23==0];fit=fit[fit%23==0]
 for kind in families[2]:
    base=f'h{h}_{tag}_{kind}'
    if (folder/(base+'.npz')).exists():continue
    hist=run(kind,tr,tune,42,50,True)
    epochs=int(np.argmin(hist))+1
    preds=np.stack([run(kind,fit,va,seed,epochs,False) for seed in [42,43,44]])
    save(base,positions=va,pred=preds,history=hist,epochs=epochs)
    notify(f'{h}h {tag} {kind} | 3 seeds saved | {epochs} epochs selected on 2022')
