from pathlib import Path
from datetime import datetime
import pandas as pd,numpy as np,json,hashlib
O=Path(__file__).resolve().parent
V=O.parent/'aligarh_cv';P=O.parent/'aligarh_512'
def log(s):
 print(s,flush=True)
 with open(O.parents[1]/'LIVE_TRAINING.txt','a',encoding='utf8') as f:f.write('\n'+datetime.now().isoformat(timespec='seconds')+' ALIGARH MATCH | '+s+'\n')
def check():
 for folder,root in [(V,V.parent),(P,P)]:
  for line in (folder/'manifest.txt').read_text().splitlines():
   h,name=line.split(' ',1)
   if hashlib.sha256((root/name).read_bytes()).hexdigest()!=h:raise ValueError(name)
def read(p):return pd.read_csv(p,parse_dates=['date'],index_col='date')
def write(x,n):x.to_csv(O/(n+'.csv'),index=False)
if __name__=='__main__':
 check()
 stations={k:read(P/(k+'.csv')) for k in ['R','C','Mean']}
 lock=json.loads((V/'locked.json').read_text())
 dates={k:x.index for k,x in stations.items()}
 shared=dates['Mean'][dates['Mean']>='2023-07-01']
 assert shared.equals(dates['C'].intersection(dates['R'])[-42:])
 def hist(site,t):
  ix=dates[site];i=ix.get_loc(t);return ix[i-14:i]
 time=[]
 for t in dates['C'][dates['C']>='2023-07-01']:
  H=hist('C',t);B=hist('R',t) if t in shared else None
  time.append([t,H[-1],(t-H[-1]).days,B[-1] if B is not None else None,(t-B[-1]).days if B is not None else None,t in shared,B is not None and B[-1]==H[-1],B is not None and B.equals(H)])
 cal=pd.DataFrame(time,columns='date C_origin C_gap R_and_Mean_origin R_and_Mean_gap shared origin history14'.split())
 write(cal,'calendar')
 cuts={n:pd.DatetimeIndex(cal.loc[cal[n],'date']) for n in ['shared','origin','history14']}
 for name,days in [('3d',[3]),('4d',[4]),('5to7d',[5,6,7]),('3to4d',[3,4])]:
  cuts[name]=pd.DatetimeIndex(cal.loc[cal.origin&cal.C_gap.isin(days),'date'])
 assert [len(cuts[x]) for x in ['shared','origin','history14']]==[42,41,28]
 log('Verified archives. Shared targets 42, same preceding date 41, same 14 prior dates 28.')
 oldaudit=pd.read_csv(O.parent/'aligarh_audit/matched_histories.csv')
 rows=[];forecasts=[];intervals=[];imp=[];weights=[];influence=[]
 for tag,L in lock.items():
  site,pm=tag.split('_');x=read(V/tag/'predictions.csv');s=stations[site]
  assert x.index.equals(s.index[s.phase=='test'])
  np.testing.assert_allclose(x.actual,s.loc[x.index,pm])
  np.testing.assert_allclose(x.Persistence,s[pm].shift(1).loc[x.index])
  old=json.loads((P/tag/'choice.json').read_text())
  histold=read(P/tag/'predictions.csv').loc[x.index]
  props={}
  for name in ['original','old_weights_refit','pooled','balanced','worst']:
   if name in ('original','old_weights_refit'):
    r=old['ensembles'][old['choice']];w=np.array(r['weights']);base=histold if name=='original' else x
   else:
    r=L['sets'][L[name]];w=np.array(r[name]['w']);base=x
   np.testing.assert_allclose(x[name],base[r['members']].values@w)
   a=dict(zip(r['members'],w));prop=a.get('Prophet',0.)
   props[name]=prop
   weights.append([tag,name,prop,' + '.join(r['members']),*list(w)+[0.]*(3-len(w))])
   if prop<1-1e-10:
    v=sum(base[m]*b for m,b in a.items() if m!='Prophet')/(1-prop)
    x[name+'_no_date']=v
  names=['Persistence','Mean7','ARIMA','HW','Prophet','RF','XGB','CNN','LSTM','BiLSTM','CNN_LSTM','ConvLSTM2D','original','old_weights_refit','cv_single','pooled','balanced','worst','balanced_fixed','worst_fixed']+[c for c in x if c.endswith('_no_date')]
  forecasts.append(x[['actual']+names].assign(series=tag).reset_index())
  for sample,ix in dict(native=x.index,**cuts).items():
   z=x.loc[ix];y=z.actual.values;e=z[names].values-y[:,None];rm=np.sqrt((e*e).mean(0))
   for j,key in enumerate(names):
    v=z[key].values;err=e[:,j]
    rows.append([tag,sample,key,len(ix),rm[j],abs(err).mean(),1-sum(err**2)/sum((y-y.mean())**2) if np.ptp(y)>0 else np.nan,err.mean(),(err**2).mean(),100*np.mean(abs(err/y)),200*np.mean(abs(err)/(abs(y)+abs(v)))])
   if sample in ['shared','origin','history14']:
    audit=oldaudit[(oldaudit.series==tag)&(oldaudit.history==dict(shared=0,origin=1,history14=14)[sample])].iloc[0]
    for k in ['original','Persistence','pooled','balanced','worst']:np.testing.assert_allclose(rm[names.index(k)],audit[k])
   if sample not in ['shared','origin','history14','native']:continue
   for days in (14,21,28):
    group=(ix-pd.Timestamp('2023-07-01')).days//days
    agg=pd.DataFrame(np.column_stack([np.ones(len(ix)),e**2])).groupby(group).sum().values
    B=len(agg);wts=np.random.default_rng(42).multinomial(B,np.full(B,1/B),size=5000)
    val=wts@agg;boot=np.sqrt(val[:,1:]/val[:,[0]])
    for a,b in [('pooled','Persistence'),('pooled','original'),('balanced','pooled'),('worst','pooled'),('old_weights_refit','original'),('pooled','old_weights_refit'),('worst_fixed','pooled')]+[(k+'_no_date',k) for k in ['original','pooled','balanced','worst'] if k+'_no_date' in names]:
     i,j=names.index(a),names.index(b)
     intervals.append([tag,sample,a,b,len(ix),days,B,rm[i]-rm[j],*np.percentile(boot[:,i]-boot[:,j],[2.5,97.5])])
   if sample=='shared':
    loo=np.sqrt(np.maximum(0,((e**2).sum(0)-e**2)/(len(ix)-1)))
    for b in ['Persistence','original']:
     i,j=names.index('pooled'),names.index(b)
     for day,diff in zip(ix,loo[:,i]-loo[:,j]):influence.append([tag,day,b,rm[i]-rm[j],diff,diff*(rm[i]-rm[j])<0])
 scores=pd.DataFrame(rows,columns='series sample model n RMSE MAE R2 bias MSE MAPE sMAPE'.split())
 write(scores,'metrics');write(pd.concat(forecasts),'forecasts')
 write(pd.DataFrame(weights,columns='series method Prophet_weight members w1 w2 w3'.split()),'components')
 write(pd.DataFrame(intervals,columns='series sample method reference n block_days blocks delta lower upper'.split()),'intervals')
 write(pd.DataFrame(influence,columns='series omitted comparator full_delta remaining_delta reversal'.split()),'influence')
 tab=scores.pivot(index=['series','sample','n'],columns='model',values='RMSE').reset_index()
 write(tab,'comparison')
 for subset,t in tab.groupby('sample'):
  print(subset,t.n.unique(),(t.pooled<t.original).sum(),(t.pooled<t.Persistence).sum())
 print(tab.query("sample=='origin'")[['series','original','Persistence','pooled','balanced','worst','pooled_no_date']].round(4).to_string(index=False))
 log('All nine series checked against prior audit. Calculated gap groups, calendar-block intervals, leave-one-date-out effects and fixed-weight Prophet sensitivity.')
