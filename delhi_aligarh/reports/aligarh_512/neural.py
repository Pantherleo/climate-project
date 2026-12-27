from prepare import *
import torch,sys
from torch import nn
torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
class Model(nn.Module):
 def __init__(self,name):
  super().__init__();self.name=name;size=16
  if name=='ConvLSTM2D':
   self.gate=nn.Conv2d(9,32,(1,3),padding=(0,1))
  elif name=='CNN' or name=='CNN_LSTM':
   self.conv=nn.Sequential(nn.Conv1d(1,16,3),nn.ReLU(),nn.MaxPool1d(2))
   if name=='CNN':size=96
   else:self.rnn=nn.LSTM(16,16,batch_first=True)
  else:
   self.rnn=nn.LSTM(1,16,batch_first=True,bidirectional=name=='BiLSTM')
   if name=='BiLSTM':size=32
  self.head=nn.Sequential(nn.Dropout(.2),nn.Linear(size,1))
 def forward(self,x):
  if self.name=='ConvLSTM2D':
   h=x.new_zeros(len(x),8,1,2);c=h
   for frame in x.reshape(-1,7,1,1,2).unbind(1):
    i,f,g,u=self.gate(torch.cat([frame,h],1)).chunk(4,1)
    c=f.sigmoid()*c+i.sigmoid()*g.tanh();h=u.sigmoid()*c.tanh()
   v=h.flatten(1)
  else:
   x=self.conv(x[:,None,:]).transpose(1,2) if hasattr(self,'conv') else x[:,:,None]
   if self.name=='CNN':v=x.flatten(1)
   else:
    _,(h,_)=self.rnn(x);v=h.transpose(0,1).reshape(len(x),-1)
  return self.head(v).flatten()
def run(tag):
 d,y,X,n,b,c=load(tag)
 mu,sd=y[:n].mean(),y[:n].std()
 x=torch.tensor((X-mu)/sd,dtype=torch.float32);t=torch.tensor((y[14:]-mu)/sd,dtype=torch.float32)
 out=d.iloc[n:][['date']].copy();history=[]
 for name in nets:
  for seed in [42,43,44]:
   path=o/'checkpoints'/f'{tag}_{name}_{seed}.pt'
   torch.manual_seed(seed);model=Model(name);opt=torch.optim.Adam(model.parameters(),lr=.001)
   best=np.inf
   for epoch in range(1,61):
    model.train()
    for idx in torch.randperm(n-14).split(16):
     opt.zero_grad();loss=(model(x[idx])-t[idx]).square().mean();loss.backward();opt.step()
    model.eval()
    with torch.no_grad():err=((model(x[:b-14]).numpy()*sd+mu)-y[14:b])**2
    val=np.sqrt(err[n-14:].mean());history.append([tag,name,seed,epoch,np.sqrt(err[:n-14].mean()),val])
    if val<best:
     best=val;ep=epoch;state={k:v.clone() for k,v in model.state_dict().items()}
    if epoch-ep>=8:break
   torch.save(dict(state=state,seed=seed,epoch=ep,mu=float(mu),sd=float(sd),model=name),path)
   model.load_state_dict(state)
   with torch.no_grad():pred=model(x[n-14:]).numpy()*sd+mu
   replay=Model(name);replay.load_state_dict(torch.load(path,weights_only=True)['state']);replay.eval()
   with torch.no_grad():np.testing.assert_allclose(replay(x[n-14:]).numpy()*sd+mu,pred,atol=1e-5)
   assert abs(np.sqrt(np.mean((pred[:b-n]-y[n:b])**2))-best)<.0001
   out[name+str(seed)]=pred
  out[name]=out[[name+str(s) for s in [42,43,44]]].mean(axis=1)
  log(tag+' '+name+' | three seeds saved and replayed')
 out.to_csv(o/(tag+'_nn.csv'),index=False)
 pd.DataFrame(history,columns='series model seed epoch fit selection'.split()).to_csv(o/(tag+'_history.csv'),index=False)
if __name__=='__main__':
 (o/'checkpoints').mkdir(exist_ok=True)
 for tag in tags[int(sys.argv[1])::3]:run(tag)
