from pathlib import Path
import numpy as np,pandas as pd
from docx import Document
o=Path(__file__).parent
d=Path('reports/runs/delhi_local/7a1507667c67')
t=Document('manuscript/Delhi_Aligarh_CPCB_Heatmap.docx').tables
r=pd.read_csv(o/'recomputed.csv').set_index(['task','series','model'])
checks=[]
def test(i,tag,k,y,org='Delhi1'):
 z=r.loc[(org,tag,k)]
 for name,v in y.items():
  digits=len(v.split('.')[-1])
  checks.append([i,tag,k,name,v,z[name],abs(z[name]-float(v.replace(',','')))<=.50001*10**(-digits)])
for i in [3,5,6,7,8,17,20]:
 for row in t[i].rows[1:]:
  v=[c.text.strip() for c in row.cells]
  name=v[0].replace('–','_')
  model={'Persistence':'persistence','Seasonal naïve':'seasonal'}.get(name,name)
  if i in [3,7]:test(i,'Delhi_PM25' if i==3 else 'Delhi_PM10',model,dict(zip(['MAE','RMSE','R2','MAPE'] if i==3 else ['MAE','MSE','RMSE','R2','MAPE'],v[2:])))
  if i in [5,6,8]:
   model='E8_'+{'Equal':'equal','Inverse RMSE':'inverse','Grid':'grid','Constrained':'exact','Bayesian':'bayes'}[name] if i==6 else name[:2]+'_bayes'
   test(i,'Delhi_PM10' if i==8 else 'Delhi_PM25',model,dict(zip(['MAE','MSE','RMSE','R2','MAPE'],v[1:])))
  if i==17:
   tag=name.replace(' ','_').translate(str.maketrans('₁₀₂','102'))
   test(i,tag,'Persistence',dict(RMSE=v[2]),'aligarh_512')
   test(i,tag,v[3],dict(RMSE=v[4]),'aligarh_512')
   test(i,tag,v[5],dict(RMSE=v[6],MAE=v[7],R2=v[8]),'aligarh_512')
  if i==20:
   for j,p in enumerate(['SO2','NO2','PM10']):test(i,'Mean_'+p,{'Last 7 mean':'Mean7','Pooled E9':'pooled'}.get(name,name),dict(MAE=v[1+2*j],RMSE=v[2+2*j]),'aligarh_cv')
q=pd.DataFrame(checks,columns='table_index series model metric printed recomputed matches'.split());q.to_csv(o/'printed.csv',index=False);print(len(q),q[~q.matches].head())
Y=np.load(d/'independent/inputs.npy')[-1]
events=[]
for j,p in enumerate(['PM25','PM10']):
 threshold=np.nanpercentile(Y[:43824,j],90)
 for h in [1,24]:
  z=pd.read_csv(d/('independent/Delhi_'+p+'_forecasts.csv.gz' if h==1 else 'extended/pred_24_Delhi_'+p+'.csv.gz'))
  for k in ['persistence','E8_bayes' if h==1 else ['E8_robust','E1_robust'][j]]+(['Prophet'] if h==24 else []):
   obs=z.actual>=threshold;pred=z[k]>=threshold
   events.append([p,h,k,threshold,sum(obs),sum(obs&pred),sum(~obs&pred),sum(obs&pred)/sum(obs),sum(obs&pred)/sum(pred)])
e=pd.DataFrame(events,columns='pollutant lead model threshold observed hits false_positives recall precision'.split());print(e.round(3).to_string(index=False));e.to_csv(o/'events.csv',index=False)
q=pd.read_csv(o/'gas_pairs.csv')
sensitivity=[]
for site in ('R','C','Mean'):
 dates=q.date_b if site=='Mean' else q[q.station_b==site].date_b
 for p in ['NO2','SO2']:
  z=pd.read_csv('reports/aligarh_cv/'+site+'_'+p+'/validation.csv')
  for group in [z,z[~z.date.isin(dates)]]:
   r=group[['ARIMA','HW','Prophet','RF','XGB','LSTM','BiLSTM','CNN','CNN_LSTM','ConvLSTM2D','Persistence']].sub(group.actual,axis=0).pow(2).mean()**.5
   sensitivity.append([site,p,len(group),r.drop('Persistence').idxmin(),r.ARIMA,r.Persistence])
pd.DataFrame(sensitivity,columns='site gas n best_individual ARIMA persistence'.split()).to_csv(o/'gas_sensitivity.csv',index=False)
for j,p in enumerate(['PM25','PM10']):
 t=np.nanpercentile(Y[:43824,j],90)
 z=pd.read_csv(d/('independent/Delhi_'+p+'_forecasts.csv.gz'))
 onset=(z.actual>=t)&(z.persistence<t)
 print(p,'crossings',onset.sum(),(onset&(z.E8_bayes>=t)).sum())
