import os,json
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
from prepare import *
from scipy.optimize import minimize
from scipy.special import ndtr
from scipy.spatial.distance import cdist
from scipy.linalg import solve_triangular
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


def calibrate(tag):
 d,y,X,n,b,c=load(tag);folder=o/tag;folder.mkdir(exist_ok=True)
 data=d.iloc[n:][['date','phase','gap_days']].copy().reset_index(drop=True)
 data['actual']=y[n:]
 for f in ['base','nn']:
  a=pd.read_csv(o/(tag+'_'+f+'.csv'),parse_dates=['date']);assert a.date.equals(data.date);data=data.merge(a,on='date',validate='one_to_one')
 stats=['ARIMA','HW','Prophet'];trees=['RF','XGB'];nets=['LSTM','BiLSTM','CNN','CNN_LSTM','ConvLSTM2D']
 models=stats+trees+nets
 sel=data[:24];cal=data[24:48]
 assert sel.phase.eq('selection').all() and cal.phase.eq('calibration').all()
 def rm(x):return np.sqrt(np.mean(x**2))
 def best(ms):return min(ms,key=lambda m:rm(sel[m]-sel.actual))
 single=best(models)
 sets=[['XGB',m] for m in nets]+[['HW','XGB'],['HW','LSTM'],['HW','CNN_LSTM'],[best(g) for g in [stats,trees,nets]]]
 rec={};traces=[]
 for j,ms in enumerate(sets,1):
  name='E'+str(j);err=cal[ms].values-cal.actual.values[:,None];G=err.T@err/len(err)
  for seed in range(42,47):
   w,h=bo(G,seed);traces.append([name,seed,*h])
   if seed==42:primary=w
  k=len(ms);eq=np.ones(k)/k
  sol=minimize(lambda x:x@G@x,eq,method='SLSQP',bounds=[(0,1)]*k,constraints={'type':'eq','fun':lambda x:x.sum()-1},tol=1e-11)
  assert sol.success and min(primary)>=0 and abs(sum(primary)-1)<1e-8
  rec[name]=dict(members=ms,weights=primary.tolist(),calibration=rm(err@primary),equal=eq.tolist(),exact=sol.x.tolist(),optimal=rm(err@sol.x))
 choice=min(rec,key=lambda n:rec[n]['calibration'])
 lock=dict(single=single,choice=choice,ensembles=rec)
 p=folder/'choice.json';p.write_text(json.dumps(lock,indent=2))
 (folder/'choice.sha256').write_text(hashlib.sha256(p.read_bytes()).hexdigest())
 pd.DataFrame(traces,columns=['ensemble','seed',*range(1,41)]).to_csv(folder/'search.csv',index=False)
 log(tag+f' Locked selection {single} and calibration choice {choice} before scoring. 45 GP searches finished.')
 
 return data,models,folder
def rm(x):return np.sqrt(np.mean(x**2))
def score(data,models,folder):
 p=folder/'choice.json';assert hashlib.sha256(p.read_bytes()).hexdigest()==(folder/'choice.sha256').read_text()
 info=json.loads(p.read_text());choice=info['choice'];single=info['single'];rec=info['ensembles']
 sel=data[:24];N=len(data)-48
 for n,item in rec.items():
  for method in ['weights','equal','exact']:
   data[n if method=='weights' else n+'_'+method]=data[item['members']].values@item[method]
 data.to_csv(folder/'predictions.csv',index=False)
 test=data.iloc[48:].copy()
 assert test.phase.eq('test').all() and len(test)==N
 rows=[]
 for part,x in [('selection',sel),('calibration',data.iloc[24:48]),('test',test)]:
  for n in ['Persistence','Mean7']+models+[m+str(seed) for m in nets for seed in range(42,45)]+([] if part=='selection' else [c for c in data.columns if c.startswith('E')]):
   y=x.actual.values;v=x[n].values;err=v-y
   assert np.isfinite(err).all()
   rows.append([part,n,len(err),rm(err),np.mean(abs(err)),np.mean(err**2),1-np.mean(err**2)/np.var(y),np.mean(err),100*np.mean(abs(err/y)),200*np.mean(abs(err)/(abs(y)+abs(v))),sum(v<0)])
 scores=pd.DataFrame(rows,columns='phase model n RMSE MAE MSE R2 bias MAPE sMAPE negatives'.split())
 scores.to_csv(folder/'metrics.csv',index=False)
 ci=[]
 for ref in ['Persistence',single,choice+'_equal',choice+'_exact']:
  for length in [3,5,7]:
   a=test[[choice,ref]].sub(test.actual,axis=0).values**2
   rng=np.random.default_rng(42)
   idx=(rng.integers(0,N+1-length,size=(5000,int(np.ceil(N/length)),1))+np.arange(length)).reshape(5000,-1)[:,:N]
   v=np.sqrt(a[idx].mean(1));ci.append([choice,ref,length,*np.percentile(v[:,0]-v[:,1],[2.5,97.5])])
 pd.DataFrame(ci,columns='chosen comparator block lower upper'.split()).to_csv(folder/'intervals.csv',index=False)
 
if __name__=='__main__':
 jobs=[calibrate(tag) for tag in tags]
 for job in jobs:score(*job)
 log('All 9 series scored. Moving-block intervals and metrics saved.')
