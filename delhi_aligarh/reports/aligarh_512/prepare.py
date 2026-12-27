from pathlib import Path
from datetime import datetime,date
import numpy as np,pandas as pd,hashlib,json
o=Path(__file__).resolve().parent
def log(msg):
 line=datetime.now().isoformat(timespec='seconds')+' ALIGARH 512 | '+msg
 print(line,flush=True)
 with open(o.parents[1]/'LIVE_TRAINING.txt','a',encoding='utf8') as f:f.write('\n'+line+'\n')
poll=['SO2','NO2','PM10']
tags=[r+'_'+p for r in ['R','C','Mean'] for p in poll]
nets=['LSTM','BiLSTM','CNN','CNN_LSTM','ConvLSTM2D']
def load(tag):
 r,p=tag.split('_');d=pd.read_csv(o/(r+'.csv'),parse_dates=['date'])
 y=d[p].values
 n,b,c=[sum(d.phase.isin(['fit','selection','calibration'][:i])) for i in [1,2,3]]
 X=np.lib.stride_tricks.sliding_window_view(y,14)[:-1].copy()
 assert np.array_equal(X[:,-1],y[13:-1]) and n<b<c<len(y)
 return d,y,X,n,b,c
if __name__=='__main__':
 import openpyxl,calendar,re
 src=Path.home()/'Documents/DATA Analysis Aligarh(AutoRecovered).xlsx'
 z=openpyxl.load_workbook(src,data_only=True);w=openpyxl.load_workbook(src)
 (o/'source.sha256').write_text(hashlib.sha256(src.read_bytes()).hexdigest())
 data=[]
 for year,s in enumerate(list(z)[:3],2021):
  for i,r in enumerate(s.values,1):
   v=r[0]
   if 'Monitoring' in str(v):
    heading=v;month=next(j for j in range(1,13) if calendar.month_name[j].lower() in v.lower())
    assert ('Commercial' in v or 'Residential' in v)
    station='C' if 'Commercial' in v else 'R'
   if not isinstance(r[1],(float,int)):continue
   if isinstance(v,datetime):
    assert v.year==year and month in (v.month,v.day)
    day=v.month if v.day==month else v.day
    action='swapped' if day!=v.day else 'confirmed'
   else:
    day,m,yr=map(int,re.findall(r'\d+',v));assert m==month and (yr%100==year%100 or (year==2022 and i in (128,311) and v=="19/10/2023")),(i,v,month)
    action='day-first text' if yr%100==year%100 else 'year inferred from October 2022 block'
   dt=date(year,month,day)
   rec=dict(station=station,date=dt.isoformat(),sheet=s.title,row=i,original=str(v),action=action,heading=heading)
   for p,j,k in zip(poll,[1,9,17],[6,6,3]):
    vals=r[j:j+k];assert all(isinstance(u,(int,float)) and np.isfinite(u) and u>=0 for u in vals)
    rec.update({p+'_'+str(l+1):u for l,u in enumerate(vals)})
    rec[p]=sum(vals)/k;rec[p+'_max']=max(vals);rec[p+'_reported']=r[j+k+1];rec[p+'_reported_max']=r[j+k]
    rec[p+'_delta']=rec[p]-r[j+k+1]
    rec[p+'_max_formula']=str(w[s.title].cell(i,j+k+1).value).lstrip('=')
    rec[p+'_calculation']=str(w[s.title].cell(i,j+k+2).value).lstrip('=')
   data.append(rec)
 df=pd.DataFrame(data)
 assert len(df)==512 and not df.duplicated(['station','date']).any()
 assert df.groupby('station').size().to_dict()=={'C':259,'R':253}
 assert all(g.date.is_monotonic_increasing for _,g in df.groupby('station'))
 df.to_csv(o/'audit.csv',index=False)
 flags=pd.concat([df.loc[(df[p+'_delta'].abs()>.051)|(df[p+'_max']!=df[p+'_reported_max'])].assign(pollutant=p) for p in poll])
 flags.to_csv(o/'exceptions.csv',index=False)
 a={r:g.set_index('date')[poll] for r,g in df.groupby('station')}
 a['Mean']=((a['R']+a['C'])/2).dropna()
 for r,g in a.items():
  g=g.copy();g['phase']=np.select([g.index<'2023',g.index<'2023-04',g.index<'2023-07'],['fit','selection','calibration'],'test')
  g['gap_days']=pd.to_datetime(g.index).to_series().diff().dt.days.values
  print(r,len(g),g.phase.value_counts().to_dict(),g.gap_days.max())
  g.to_csv(o/(r+'.csv'))
 print(df.action.value_counts(),flags[['date','station','pollutant','NO2_delta','NO2_calculation']])
 log(f'Validated 512 rows. {len(flags)} summary flags. {len(a["Mean"])} common dates. Inputs ready.')


