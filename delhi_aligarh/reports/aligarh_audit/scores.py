from windows import *
import json,hashlib
from collections import Counter
lock=json.loads((V/'locked.json').read_text())
met=pd.read_csv(V/'metrics.csv');paired=pd.read_csv(V/'paired.csv')
summary=pd.read_csv(V/'comparison.csv').set_index('series')
search=pd.read_csv(V/'search.csv')
allrows=[];checks=Counter()
for tag,L in lock.items():
 old=pd.read_csv(P/tag/'predictions.csv',index_col=0).query("phase=='test'")
 a,b=[pd.read_csv(V/tag/f,index_col=0) for f in ['validation.csv','predictions.csv']]
 assert old.index.equals(b.index) and max(a.index)<min(b.index)
 for df in (a,b):
  assert df.index.is_unique
  assert all(v==['Winter','Winter','Pre-monsoon','Pre-monsoon','Pre-monsoon','Monsoon','Monsoon','Monsoon','Monsoon','Post-monsoon','Post-monsoon','Winter'][int(d[5:7])-1] for d,v in df.season.items())
 fam=[['ARIMA','HW','Prophet'],['RF','XGB'],['LSTM','BiLSTM','CNN','CNN_LSTM','ConvLSTM2D']]
 winner=lambda names:min(names,key=lambda m:np.linalg.norm(a[m]-a.actual))
 assert winner(sum(fam,[]))==L['single']
 assert L['sets']['E9']['members']==list(map(winner,fam))
 for mode in ['pooled','balanced','worst']:
  costs={}
  for name,r in L['sets'].items():
   w=np.array(r[mode]['w'])
   assert min(w)>=0 and abs(w.sum()-1)<1e-7
   err=(a[r['members']].values@w-a.actual)**2
   group=err.groupby(a.season).mean()
   cost={'pooled':err.mean(),'balanced':group.mean(),'worst':group.max()}[mode]**.5
   costs[name]=cost
   q=search[(search.series==tag)&(search.ensemble==name)&(search.method==mode)]
   assert len(q)==5 and (np.diff(q.values[:,4:].astype(float),axis=1)<=1e-10).all()
   np.testing.assert_allclose([r[mode]['loss'],q[q.seed==42]['40'].item()],cost)
   np.testing.assert_allclose(b[r['members']].values@w,b[name+'_'+mode])
   checks['objectives']+=1
  assert L[mode]==min(costs,key=costs.get)
  np.testing.assert_allclose(b[mode],b[L[mode]+'_'+mode])
 for row in met[met.series==tag].itertuples():
  z={'old_test':old,'matched_test':b.loc[pd.read_csv(V/'Mean_SO2/predictions.csv').date]}.get(row.stage,a if 'validation' in row.stage else b)
  if row.group.startswith('fold'):z=z[z.fold==int(row.group[-1])]
  elif row.group!='all':z=z[z.season==row.group]
  v=z[row.model].values;y=z.actual.values;e=v-y
  assert row.n==len(v)
  np.testing.assert_allclose([row.RMSE,row.MAE,row.R2,row.MSE,row.bias,row.MAPE,row.sMAPE,row.negatives],[np.linalg.norm(e)/len(e)**.5,np.mean(abs(e)),1-e.dot(e)/sum((y-y.mean())**2),e.dot(e)/len(e),np.mean(e),np.mean(abs(e/y))*100,np.mean(abs(e)/(abs(y)+abs(v)))*200,sum(v<0)],atol=1e-8)
  checks['metric rows']+=1
 for r in paired[paired.series==tag].itertuples():
  n=len(b);k=r.block
  starts=np.random.default_rng(42).integers(n-k+1,size=(5000,(n+k-1)//k))
  sample=np.lib.stride_tricks.sliding_window_view(np.arange(n),k)[starts].reshape(5000,-1)[:,:n]
  def boot(m):return np.linalg.norm((b[m]-b.actual).values[sample],axis=1)/np.sqrt(n)
  np.testing.assert_allclose([r.low,r.high],np.quantile(boot(r.method)-boot(r.reference),[.025,.975]),atol=1e-8)
  checks['CI']+=1
 histories=[pd.read_csv(P/(r+'.csv')).date.tolist() for r in ['R','C']]
 common=set(histories[0])&set(histories[1])
 for count in [0,1,14]:
  ids=[d for d in b.index if d in common and len(set(tuple(z[z.index(d)-count:z.index(d)]) for z in histories))==1]
  z=b.loc[ids]
  allrows.append([tag,count,len(z),ids[0],*[np.mean((z[m]-z.actual)**2)**.5 for m in ['original','Persistence','pooled','balanced','worst']]])
f=pd.DataFrame(allrows,columns='series history n first original Persistence pooled balanced worst'.split())
f.to_csv(Path(__file__).with_name('matched_histories.csv'),index=False)
print(checks)
for k,x in f.groupby('history'):print(k,x.n.unique(),sum(x.pooled<x.original),sum(x.pooled<x.Persistence))
print(f[f.series.str.startswith('Mean')].round(3).to_string(index=False))
print((100*(1-summary.pooled/summary.original)).round(2))
