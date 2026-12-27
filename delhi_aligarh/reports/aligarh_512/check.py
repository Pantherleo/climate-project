from prepare import *
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
base=['ARIMA','HW','Prophet','RF','XGB']+nets
bench=['Persistence','Mean7']
ens=['E'+str(j) for j in range(1,10)]
def read(tag):
 f=o/tag
 return json.loads((f/'choice.json').read_text()),pd.read_csv(f/'predictions.csv',index_col='date',parse_dates=True).query("phase=='test'"),pd.read_csv(f/'metrics.csv').query("phase=='test'").set_index('model')
if __name__=='__main__':
 assert len(list((o/'checkpoints').glob('*.pt')))==135
 raw=pd.read_csv(o/'audit.csv',parse_dates=['date'])
 for p,k in zip(poll,[6,6,3]):
  np.testing.assert_allclose(raw[p],raw[[p+'_'+str(j+1) for j in range(k)]].mean(axis=1))
  for r in ['R','C','Mean']:
   x=raw.pivot(index='date',columns='station',values=p)
   target=x[r].dropna() if r!='Mean' else x.dropna().mean(axis=1)
   np.testing.assert_allclose(target,pd.read_csv(o/(r+'.csv'))[p])
   assert target.index.equals(pd.DatetimeIndex(pd.read_csv(o/(r+'.csv'),parse_dates=['date']).date))
 summary=[];results=[];weights=[];intervals=[];matched=[];monthly=[]
 for tag in tags:
  info,t,m=read(tag);ch=info['choice'];single=info['single']
  d,y,X,n,b,c=load(tag)
  a=pd.read_csv(o/tag/'predictions.csv')
  np.testing.assert_allclose(a.actual,y[n:]);np.testing.assert_allclose(a.Persistence,y[n-1:-1])
  assert a.date.tolist()==list(d.date[n:].dt.strftime('%Y-%m-%d'))
  for net in nets:np.testing.assert_allclose(a[net],a[[net+str(j) for j in [42,43,44]]].mean(axis=1),atol=.0001)
  for name,r in info['ensembles'].items():
   for method in ['weights','exact','equal']:
    np.testing.assert_allclose(a[r['members']].values@r[method],a[name if method=='weights' else name+'_'+method])
   weights.append([tag,name,' + '.join(r['members']),*list(r['weights']+[0])[:3],r['calibration'],r['optimal'],name==ch])
  scores=pd.read_csv(o/tag/'metrics.csv')
  for row in scores.itertuples():
   z=a[a.phase==row.phase];v=z[row.model];u=z.actual
   np.testing.assert_allclose([mean_squared_error(u,v),mean_absolute_error(u,v),r2_score(u,v),mean_squared_error(u,v)**.5],[row.MSE,row.MAE,row.R2,row.RMSE],atol=1e-8)
  assert scores.query("phase=='selection'").set_index('model').loc[base].RMSE.idxmin()==single
  assert scores.query("phase=='calibration'").set_index('model').loc[ens].RMSE.idxmin()==ch
  results.append(scores.assign(series=tag))
  intervals.append(pd.read_csv(o/tag/'intervals.csv').assign(series=tag))
  best=m.loc[base].RMSE.idxmin()
  summary.append([tag,len(t),single,ch,*m.loc[ch,['RMSE','MAE','R2']].values,m.loc['Persistence','RMSE'],m.loc[single,'RMSE'],best,m.loc[best,'RMSE'],m.loc[ch+'_equal','RMSE']])
  for month,g in t.groupby(t.index.month):
   monthly.append([tag,month,len(g),np.mean((g[ch]-g.actual)**2)**.5,(g[ch]-g.actual).mean()])
 for p in poll:
  info,t,_=read('Mean_'+p)
  for r in ['R','C','Mean']:
   lock,g,_=read(r+'_'+p);x=g.loc[t.index]
   for name in bench+base+ens:
    matched.append([r+'_'+p,name,len(x),mean_squared_error(x.actual,x[name])**.5,mean_absolute_error(x.actual,x[name]),r2_score(x.actual,x[name]),name==lock['choice']])
 def save(rows,names,name):
  f=pd.DataFrame(rows,columns=names.split());f.to_csv(o/(name+'.csv'),index=False);return f
 s=save(summary,'series n single choice RMSE MAE R2 persistence single_RMSE test_best_base test_best_RMSE equal_RMSE','summary')
 save(weights,'series id members w1 w2 w3 calibration optimal chosen','weights')
 save(matched,'series model n RMSE MAE R2 chosen','matched')
 save(monthly,'series month n RMSE bias','monthly')
 allm=pd.concat(results);allm.to_csv(o/'all_metrics.csv',index=False);pd.concat(intervals).to_csv(o/'all_intervals.csv',index=False)
 print(s.round(3).to_string(index=False));print('negative',allm.query("phase=='test'").negatives.sum())
 log(f'Validated dates, all means, selected choices, 135 checkpoints present and {len(allm)} score rows. See summary.csv.')
