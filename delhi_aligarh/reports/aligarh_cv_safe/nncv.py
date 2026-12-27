from common import *
from neural import Model,torch
for tag in tags[int(sys.argv[1])::int(sys.argv[2])]:
 for k,f,d,y,X,n in folds(tag):
  if verify(f,tag,'nn',n):continue
  mu,sd=y[:n].mean(),y[:n].std()
  x=torch.tensor((X-mu)/sd,dtype=torch.float32);t=torch.tensor((y[14:n]-mu)/sd,dtype=torch.float32)
  out=d.iloc[n:][['date']].copy()
  for name in nets:
   for seed in [42,43,44]:
    torch.manual_seed(seed);model=Model(name);opt=torch.optim.Adam(model.parameters(),lr=.001)
    for ep in range(25):
     for idx in torch.randperm(n-14).split(16):
      opt.zero_grad();loss=(model(x[idx])-t[idx]).square().mean();loss.backward();opt.step()
    model.eval()
    path=f/f'{name}_{seed}.pt'
    torch.save(dict(state=model.state_dict(),mu=float(mu),sd=float(sd),n=n,epochs=25),path)
    copy=Model(name);copy.load_state_dict(torch.load(path,weights_only=True)['state']);copy.eval()
    with torch.no_grad():
     pred=model(x[n-14:]);torch.testing.assert_close(pred,copy(x[n-14:]))
     out[name+str(seed)]=pred.numpy()*sd+mu
   out[name]=out[[name+str(s) for s in [42,43,44]]].mean(axis=1)
  out.to_csv(f/'nn.csv',index=False)
  seal(f,tag,'nn',n)
  log(f'{tag} fold {k}/5, {n} prior observations | 15 neural fits replayed')
