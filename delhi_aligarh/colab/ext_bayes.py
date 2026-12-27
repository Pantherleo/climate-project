from ext_common import *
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
def get(i,h):
 tag=tags[i]
 y,X,tr,tune,fit,pos=arrays(i,h)
 a=pd.DataFrame(dict(actual=y[pos],persistence=y[pos-h],seasonal=y[pos-24]),index=dates[pos])
 if h==24:
    z=np.load(folder/('h24_'+tag+'_stats.npz'))
    assert np.array_equal(pos,z['positions'])
    for m in ['RF','XGB','HW','ARIMA']:a[m]=z[m]
    z=np.load(folder/(tag+'_prophet.npz'))
    assert np.array_equal(pos,z['positions'])
    a['Prophet']=z['pred']
 else:
    test=pd.read_csv(out/(tag+'_forecasts.csv.gz'),parse_dates=['time']).set_index('time')
    for m in models[:5]:
        z=np.load(d/(tag+'_'+m+'.npz'))
        assert np.array_equal(np.r_[z['positions'],dates.get_indexer(test.index)],pos)
        a[m]=np.r_[z['pred'],test[m]]
 hist={}
 for m in families[2]:
    z=np.load(folder/(f'h{h}_{tag}_{m}.npz'))
    assert np.array_equal(pos,z['positions'])
    for j,seed in enumerate((42,43,44)):a[m+str(seed)]=z['pred'][j]
    a[m]=z['pred'].mean(0);hist[m]=min(z['history'])
 assert np.isfinite(a.values).all()
 return a,min(hist,key=hist.get)
if __name__=='__main__':
 lock={};rows=[];traces=[]
 for h in [24,1]:
  for i,tag in enumerate(tags):
    a,dl=get(i,h);a=a.loc['2024'];ss=season(a.index)
    assert np.bincount(ss,minlength=4).min()>=20
    sets=[['XGB',m] for m in families[2]]+[['HW',m] for m in ['XGB','LSTM','CNN_LSTM']]+[['HW','XGB',dl]]
    info={}
    for n,ms in enumerate(sets,1):
        e='E'+str(n);err=a[ms].values-a.actual.values[:,None]
        gram=lambda x:x.T@x/len(x)
        info[e]={'models':ms}
        for mode,G in [('pooled',np.stack([gram(err)])),('robust',np.stack([gram(err[ss==j]) for j in range(4)]))]:
            optimum=exact(G);lower=np.sqrt(max(optimum@g@optimum for g in G))
            for seed in range(42,47):
                w,hist=bo(G,seed)
                assert min(w)>=0 and abs(w.sum()-1)<1e-7 and hist[-1]>=lower-1e-5
                traces.append([h,tag,e,mode,seed,*hist])
                if seed==42:
                    info[e][mode]=dict(weights=w.tolist(),exact=optimum.tolist(),loss=hist[-1])
                    rows.append([h,tag,e,mode,' + '.join(ms),hist[-1],lower,hist[-1]-lower,*w.tolist()+[0.]*(3-len(w))])
    rec={mode:min(info,key=lambda e:info[e][mode]['loss']) for mode in ['robust','pooled']}
    rec['sets']=info
    lock[f'{h}_{tag}']=rec
    notify(f"{h}h {tag} | 8 pairs/triples, 5 BO seeds, exact check OK. Robust choice {rec['robust']}")
 pd.DataFrame(rows,columns='lead series set method components RMSE optimal gap w1 w2 w3'.split()).to_csv(folder/'calibration.csv',index=False)
 pd.DataFrame(traces,columns=['lead','series','set','method','seed',*range(1,41)]).to_csv(folder/'search.csv',index=False)
 p=folder/'frozen.json';p.write_text(json.dumps(lock,indent=2))
 (folder/'sha256.txt').write_text(hashlib.sha256(p.read_bytes()).hexdigest())
 notify('Extended weights locked on 2024. Test scoring ready.')
