from study import *
from scipy.special import ndtr
from scipy.spatial.distance import cdist
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
live('BAYESIAN ENSEMBLES | 2024 calibration | 72 base fits saved')
def bo(G,seed):
 rng=np.random.default_rng(seed)
 k=len(G)
 W=rng.dirichlet(np.ones(k),10)
 W[:k]=np.eye(k);W[k]=1/k
 def kernel(x,y):
    a=cdist(x,y)*np.sqrt(5)/.45
    return (1+a+a*a/3)*np.exp(-a)
 def score(w):return np.sqrt(((w@G)*w).sum(1))
 for step in range(30):
    z=score(W);z=(z-z.mean())/max(z.std(),1e-10)
    L=np.linalg.cholesky(kernel(W,W)+1e-9*np.eye(len(W)))
    cand=rng.dirichlet(np.ones(k),400)
    if k==3:
        cand[:120,np.arange(120)%3] if False else None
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
lock={};logs=[];bench=[]
for tag in tags:
 f=pd.read_csv(d/(tag+'.csv'))
 for m in models:
    z=np.load(d/(tag+'_'+m+'.npz'))
    assert np.array_equal(pd.to_datetime(f.time).values,np.datetime64('2019-01-01T00')+z['positions'].astype('timedelta64[h]'))
    f[m]=z['pred']
 sel=f[f.phase=='selection'];cal=f[f.phase=='calibration']
 assert sel.time.max()<'2024-07'<=cal.time.min() and cal.time.max()<'2025'
 best=lambda names:min(names,key=lambda m:np.mean((sel[m]-sel.actual)**2))
 combos=[['XGB',m] for m in families[2]]+[['HW',m] for m in ['XGB','LSTM','CNN_LSTM']]+[[best(g) for g in families]]
 rec={'single':best(models),'ensembles':{}}
 for i,ms in enumerate(combos,1):
    key='E'+str(i)
    E=cal[ms].values-cal.actual.values[:,None];G=E.T@E/len(E)
    k=len(ms);eq=np.ones(k)/k
    inv=1/np.sqrt(G.diagonal());inv/=inv.sum()
    obj=lambda w:float(w@G@w)
    res=minimize(lambda w:obj(w)/G.max(),eq,method='SLSQP',bounds=[(0,1)]*k,constraints={'type':'eq','fun':lambda w:w.sum()-1},tol=1e-12)
    assert res.success
    grid=np.array([[a,100-a] for a in range(101)] if k==2 else [[a,b,100-a-b] for a in range(101) for b in range(101-a)])/100
    methods={'equal':eq,'inverse':inv,'grid':grid[((grid@G)*grid).sum(1).argmin()],'exact':res.x}
    for seed in range(42,47):
        w,h=bo(G,seed)
        logs.append([tag,key,seed,*h])
        if seed==42:methods['bayes']=w
    weights={}
    for method,w in methods.items():
        assert np.isclose(sum(w),1) and min(w)>=-1e-8
        weights[method]=w.tolist()
        bench.append([tag,key,' + '.join(ms),method,np.sqrt(obj(w)),*w.tolist()+[0.]*(3-k)])
    rec['ensembles'][key]=dict(models=ms,weights=weights,rmse=np.sqrt(obj(methods['bayes'])))
 rec['chosen']=min(rec['ensembles'],key=lambda q:rec['ensembles'][q]['rmse'])
 lock[tag]=rec
 live(tag+'  calibrated 8 ensembles / 5 seeds. Locked choice '+rec['chosen'])
pd.DataFrame(logs,columns=['series','ensemble','seed',*range(1,41)]).to_csv(out/'convergence.csv',index=False)
pd.DataFrame(bench,columns=['series','ensemble','components','method','RMSE','w1','w2','w3']).to_csv(out/'calibration.csv',index=False)
p=out/'locked.json';p.write_text(json.dumps(lock,indent=2))
(out/'locked.sha256').write_text(hashlib.sha256(p.read_bytes()).hexdigest())
live('Weights frozen. Independent test follows, one hour ahead.')
