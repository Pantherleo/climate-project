from pathlib import Path
import pandas as pd,numpy as np
root=Path('reports/runs/delhi_local/7a1507667c67')
out=Path('reports/delhi_final')
y=np.load(root/'independent/inputs.npy')
rows=[]
for k,r in enumerate(['R1','R2','R3','Delhi']):
 for j,p in enumerate(['PM25','PM10']):
  tag=r+'_'+p
  a=pd.read_csv(root/'independent'/(tag+'_forecasts.csv.gz'),index_col=0,parse_dates=True)
  s=pd.Series(y[k,:,j],index=pd.date_range('2019-01-01',periods=y.shape[1],freq='h'))
  high=s.loc['2025':]>=s.loc[:'2023'].quantile(.9)
  for _,x in high[high].groupby((~high).cumsum()):
   z=a.reindex(x.index)
   if len(x)>=3:
    peak=s[x.index].idxmax()
    rows.append([tag,x.index[0],x.index[-1],len(x),z.actual.count(),peak,s[peak],z.selected[peak],z.Prophet[peak],z.persistence[peak]])
  for _,q in pd.read_csv(root/'extended/original_repeats.csv').query('series==@tag').iterrows():
   if q.seed==42:pred=a[q.model].values
   else:
    f=np.load(root/'extended'/f'repeat_{tag}_{q.model}_{q.seed}.npz')
    dt=s.index[f['positions']];mask=dt.year>=2025
    assert a.index.equals(dt[mask]);pred=f['pred'][mask]
   assert abs(np.sqrt(((pred-a.actual)**2).mean())-q.RMSE)<1e-4
df=pd.DataFrame(rows,columns='series start end hours eligible peak_time observed ensemble Prophet persistence'.split())
df.to_csv(out/'episodes.csv',index=False)
for name,x in df.groupby('series'):
 b=x.dropna()
 print(name,len(x),len(b),sum(b.ensemble<b.observed),round((b.ensemble-b.observed).mean(),3),round(abs(b.ensemble-b.observed).mean(),3))
