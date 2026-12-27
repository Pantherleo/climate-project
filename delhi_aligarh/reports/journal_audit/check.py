from pathlib import Path
import pandas as pd,numpy as np,openpyxl,hashlib
from docx import Document
a=Path('reports/aligarh_512');cv=a.parent/'aligarh_cv';out=Path(__file__).parent
d=Path('reports/runs/delhi_local/7a1507667c67')
f=Path.home()/'Documents/DATA Analysis Aligarh(AutoRecovered).xlsx'
assert hashlib.sha256(f.read_bytes()).hexdigest()==(a/'source.sha256').read_text()
w=openpyxl.load_workbook(f,data_only=True)
x=pd.read_csv(a/'audit.csv')
cols=x.filter(regex='^(SO2|NO2)_[0-9]$').columns
for r in x.itertuples():
 raw=[c.value for c in w[r.sheet][r.row]]
 np.testing.assert_allclose(raw[1:7]+raw[9:15]+raw[17:20],[getattr(r,k) for k in list(cols)+['PM10_1','PM10_2','PM10_3']])
for sh in list(w)[:3]:print(sh.title,set((str(row[1]),str(row[6]),str(row[19])) for row in sh.values if 'hr' in str(row[1]).lower()))
pairs=x.merge(x,on=list(cols),suffixes=('_a','_b')).query('date_a<date_b')
pairs[['station_a','date_a','row_a','station_b','date_b','row_b','PM10_a','PM10_b',*cols]].to_csv(out/'gas_pairs.csv',index=False)
print('pairs',len(pairs))
rows=[]
def check(task,tag,z,m):
 for r in m.itertuples():
  k=getattr(r,'model',getattr(r,'forecast',None))
  v=z[k].values;y=z.actual.values;e=v-y
  scores=[np.sqrt((e**2).mean()),abs(e).mean(),1-(e**2).sum()/((y-y.mean())**2).sum(),(e**2).mean(),100*abs(e/y).mean()]
  diff=max(abs(np.array(scores)-[r.RMSE,r.MAE,r.R2,r.MSE,getattr(r,'MAPE',getattr(r,'MAPE_pct',None))]))
  rows.append([task,tag,k,len(y),*scores,diff])
Y=np.load(d/'independent/inputs.npy')
index=pd.date_range('2019-01-01',periods=65712,freq='h')
for i,area in enumerate(['R1','R2','R3','Delhi']):
 for j,p in enumerate(['PM25','PM10']):
  tag=area+'_'+p
  s=pd.Series(Y[i,:,j],index)
  for h,folder,file in [(1,'independent',tag+'_forecasts.csv.gz'),(24,'extended','pred_24_'+tag+'.csv.gz')]:
   z=pd.read_csv(d/folder/file,index_col=0,parse_dates=[0])
   ok=s.notna()&s.shift(h).notna()&s.shift(24).notna()&(s.ffill(limit=2).shift(h).rolling(24).count()==24)&(index.year>=2025)
   if h==24:ok&=index.hour==0
   assert z.index.equals(index[ok])
   for col,lag in [('actual',0),('persistence',h),('seasonal',24)]:np.testing.assert_allclose(z[col],s.shift(lag)[ok])
   m=pd.read_csv(d/folder/'test_metrics.csv') if h==1 else pd.read_csv(d/folder/'metrics.csv').query('lead==24 and season=="All"')
   check('Delhi'+str(h),tag,z,m[m.series==tag])
for site in ['R','C','Mean']:
 b=pd.read_csv(a/(site+'.csv'),index_col=0)
 for pol in ['SO2','NO2','PM10']:
  tag=site+'_'+pol
  for root in [a,cv]:
   z=pd.read_csv(root/tag/'predictions.csv',index_col=0)
   if root==a:z=z.query('phase=="test"')
   assert z.index.equals(b[b.phase=='test'].index)
   np.testing.assert_allclose(z.actual,b.loc[z.index,pol])
   np.testing.assert_allclose(z.Persistence,b[pol].shift()[z.index])
   m=pd.read_csv(a/tag/'metrics.csv').query('phase=="test"') if root==a else pd.read_csv(cv/'metrics.csv').query('stage=="all_test" and series==@tag')
   check(root.name,tag,z,m)
res=pd.DataFrame(rows,columns='task series model count RMSE MAE R2 MSE MAPE max_abs_difference'.split())
res.to_csv(out/'recomputed.csv',index=False)
print(res.groupby('task').max_abs_difference.agg(['size','max']))
