from pathlib import Path
import pandas as pd,numpy as np,hashlib
root=Path('reports/cpcb_check')
out=root/'pollutants';out.mkdir(exist_ok=True)
st=pd.read_csv('colab/regions/stations.csv')
m=pd.read_csv(root/'official_check.csv').drop_duplicates('file')
idx=pd.date_range('2019-01-01',periods=65712,freq='h')
gas=['CO','NO','NO2','Ozone','SO2','NH3']
v=[]
for sid in st.station_id:
 a=[]
 for r in m[m.station_id==sid].sort_values('year').itertuples():
  f=root/'official'/r.file
  assert hashlib.sha256(f.read_bytes()).hexdigest()==r.sha256
  z=pd.read_csv(f,usecols=[0,3,4,6,7,8,9],index_col=0,parse_dates=[0])
  z.columns=[k.split(' (')[0] for k in z]
  a.append(z[gas])
 x=pd.concat(a).reindex(idx).astype(float)
 x=x.where(np.isfinite(x)&(x>=0))
 same=x.eq(x.shift())
 v.append(x.mask(same.rolling(23).sum()==23).values)
v=np.stack(v)
city=np.zeros((len(idx),6))
for g,k in enumerate([2,8,7],1):
 a=v[st.region.values==g];n=np.isfinite(a).sum(0)
 city+=len(a)/33*np.nansum(a,axis=0)/np.where(n>=k,n,np.nan)
pm=np.load('reports/runs/delhi_local/7a1507667c67/independent/inputs.npy')[-1]
daily=pd.DataFrame(np.column_stack([city,pm]),columns=gas+['PM2.5','PM10'],index=idx).resample('D').mean()
C=daily.corr();N=daily.notna().astype(int);N=N.T@N
for name,x in [('daily',daily),('pearson',C),('counts',N)]:x.to_csv(out/(name+'.csv'))
print(C.round(3).to_string(),N.min().min(),N.max().max(),len(daily.dropna()))
