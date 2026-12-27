import os
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
from common import *
from scipy.optimize import minimize
from scipy.special import ndtr
from scipy.spatial.distance import cdist
from scipy.linalg import solve_triangular
def bo(G,seed):
 def score(w):
    return np.sqrt(np.einsum('ij,sjk,ik->is',w,G,w).max(axis=1))
 rng=np.random.default_rng(seed)
 k=G.shape[-1]
 W=rng.dirichlet(np.ones(k),10)
 W[:k]=np.eye(k);W[k]=1/k
 def kernel(x,y):
    a=cdist(x,y)*np.sqrt(5)/.45
    return (1+a+a*a/3)*np.exp(-a)
 for step in range(30):
    z=score(W);z=(z-z.mean())/max(z.std(),1e-10)
    L=np.linalg.cholesky(kernel(W,W)+1e-9*np.eye(len(W)))
    cand=rng.dirichlet(np.ones(k),400)
    if k==3:

        cand[np.arange(120),np.arange(120)%3]=0
    cand[200:]=np.maximum(W[z.argmin()]+rng.normal(size=(200,k))*(.08*.86**step),0)
    cand=cand[cand.sum(1)>0];cand/=cand.sum(1,keepdims=True)
    V=solve_triangular(L,kernel(W,cand),lower=True)
    mu=solve_triangular(L,z,lower=True)@V
    sd=np.sqrt(np.maximum(1-(V*V).sum(0),1e-14))
    imp=z.min()-mu;t=imp/sd
    ei=imp*ndtr(t)+sd*np.exp(-.5*t*t)/np.sqrt(2*np.pi)
    W=np.vstack([W,cand[ei.argmax()]])
 z=score(W)
 return W[z.argmin()],np.minimum.accumulate(z)
def exact(G):
 scale=G.max()
 A=G/scale
 k=A.shape[-1]
 def err(w):return np.einsum('i,sij,j->s',w,A,w)
 opt=minimize(lambda x:x[-1],np.r_[np.ones(k)/k,1.],method='SLSQP',bounds=[(0,1)]*k+[(0,None)],constraints=[dict(type='eq',fun=lambda x:x[:-1].sum()-1),dict(type='ineq',fun=lambda x:x[-1]-err(x[:-1]))],tol=1e-11)
 assert opt.success and abs(opt.x[-1]-err(opt.x[:-1]).max())<1e-7
 return opt.x[:-1]
seasons=['Winter','Pre-monsoon','Monsoon','Post-monsoon']
def season(ix):return np.array([0,0,1,1,1,2,2,2,2,3,3,0])[ix.month-1]

modes=['pooled','balanced','worst']
def frame(tag,final=False):
 rows=[]
 for k,f,d,y,X,n in folds(tag):
  if (k==5)!=final:continue
  for part in ['base','nn']:
   if not verify(f,tag,part,n):raise RuntimeError('Missing fold '+str(f))
  a=pd.read_csv(f/(tag+'_base.csv'),parse_dates=['date'])
  b=pd.read_csv(f/'nn.csv',parse_dates=['date'])
  assert a.date.equals(b.date) and a.date.tolist()==list(d.date.iloc[n:])
  a=a.merge(b,on='date',validate='one_to_one').set_index('date')
  a['actual']=y[n:];a['season']=np.array(seasons)[season(a.index)];a['fold']=k
  np.testing.assert_allclose(a.Persistence,y[n-1:-1])
  for net in nets:np.testing.assert_allclose(a[net],a[[net+str(i) for i in [42,43,44]]].mean(axis=1),atol=.0001)
  rows.append(a)
 df=pd.concat(rows)
 assert df.index.is_unique and df.index.is_monotonic_increasing
 if not final:assert len(df)==107 and df.index.max()<pd.Timestamp('2023-07-01') and set(df.season)==set(seasons)
 return df
def run():
 if (o/'locked.json').exists():raise RuntimeError('Selection already saved. Use a fresh run identifier.')
 rec={};logs=[];weights=[]
 for tag in tags:
  a=frame(tag);a.to_csv(o/tag/'validation.csv')
  def best(g):return min(g,key=lambda m:np.mean((a[m]-a.actual)**2))
  members=[['XGB',n] for n in nets]+[['HW',n] for n in ['XGB','LSTM','CNN_LSTM']]+[[best(g) for g in [models[:3],models[3:5],nets]]]
  opts={}
  for j,ms in enumerate(members,1):
   name='E'+str(j)
   err=a[ms].values-a.actual.values[:,None]
   gram=lambda x:x.T@x/len(x)
   gs=np.stack([gram(err[a.season==s]) for s in seasons])
   opts[name]=dict(members=ms)
   for mode,G in zip(modes,[gram(err)[None],gs.mean(0,keepdims=True),gs]):
    opt=exact(G)
    loss=lambda v:float(np.sqrt(max(v@g@v for g in G)))
    for seed in range(42,47):
     w,h=bo(G,seed)
     assert abs(w.sum()-1)<1e-7 and min(w)>=0 and h[-1]>=loss(opt)-1e-5
     logs.append([tag,name,mode,seed,*h])
     if seed==42:
      opts[name][mode]=dict(w=w.tolist(),loss=loss(w),optimal=loss(opt))
      weights.append([tag,name,mode,' + '.join(ms),*(list(w)+[0])[:3],loss(w),loss(opt)])
  rec[tag]=dict(sets=opts,single=best(models),**{mode:min(opts,key=lambda n:opts[n][mode]['loss']) for mode in modes})
  log(tag+' | 135 Bayesian searches complete. Pooled / balanced / worst: '+' / '.join(rec[tag][m] for m in modes))
 p=o/'locked.json';p.write_text(json.dumps(rec,indent=2));(o/'locked.sha256').write_text(hashlib.sha256(p.read_bytes()).hexdigest())
 pd.DataFrame(logs,columns=['series','ensemble','method','seed',*range(1,41)]).to_csv(o/'search.csv',index=False)
 pd.DataFrame(weights,columns='series ensemble method components w1 w2 w3 objective optimal'.split()).to_csv(o/'weights.csv',index=False)
 log('All choices frozen before scoring the repeated test period.')
if __name__=='__main__':run()

