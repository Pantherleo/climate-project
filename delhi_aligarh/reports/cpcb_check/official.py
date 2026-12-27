from pathlib import Path
import pandas as pd,numpy as np,hashlib,re,time,sys,datetime
out=Path('reports/cpcb_check')
raw=out/'official'
raw.mkdir(exist_ok=True)
st=pd.read_csv('data/delhi_pm/stations.csv').query('top33==1').set_index('station_id')
d=pd.read_csv('data/delhi_pm/top33_hourly.csv',parse_dates=['datetime_ist']).set_index(['station_id','datetime_ist']).sort_index()
rows=[];seen=set();errors={};diffs=[]
def norm(x):return re.sub('[^a-z0-9]','',x.lower())
def check(f,sid,y):
 s=st.loc[sid]
 assert norm(s.station+'Delhi'+s.agency) in norm(f.name) or (s.station=='Lodhi Road' and 'lodhi' in f.name), f.name
 b=pd.read_csv(f,usecols=[0,1,2],parse_dates=[0],index_col=0)
 assert list(b)==['PM2.5 (µg/m³)','PM10 (µg/m³)'] and b.index.is_unique and (b.index.year==y).all() and b.index.floor('h').equals(b.index)
 a=d.loc[sid].loc[str(y)]
 assert len(a)==(4344 if y==2026 else 8784 if y%4==0 else 8760)
 h=hashlib.sha256(f.read_bytes()).hexdigest()
 sub=[]
 for j,p in enumerate(['pm25_ug_m3','pm10_ug_m3']):
  x=a[p];v=b.iloc[:,j].reindex(a.index); ok=a.index.isin(b.index);both=x.notna()&v.notna();delta=(x-v)[both]
  bad=ok&((x.isna()!=v.isna())|(both&(x!=v)))
  if bad.any():diffs.append(pd.DataFrame(dict(station_id=sid,pollutant=p,local=x[bad],official=v[bad])))
  sub.append(dict(station_id=sid,station=s.station,agency=s.agency,year=y,pollutant=p,expected=len(x),absent_timestamp=sum(~ok),pairs=len(delta),different=(delta!=0).sum(),missing_mismatch=(ok&(x.isna()!=v.isna())).sum(),both_blank=(ok&x.isna()&v.isna()).sum(),mae=delta.abs().mean(),rmse=np.sqrt((delta**2).mean()),maximum=delta.abs().max(),file=f.name,sha256=h))
 rows.extend(sub)
for step in range(1200 if '--watch' in sys.argv else 1):
 n=len(seen)
 for f in (Path.home()/'Downloads').glob('Raw_Data_*1Hr*.csv'):
  m=re.match(r'Raw_Data_(20(?:19|2[0-6]))_(site_\d+)_',f.name)
  if not m:continue
  y,sid=m.groups()
  if sid not in st.index or (sid,y) in seen:continue
  try:
   dest=raw/f.name
   if not dest.exists():dest.write_bytes(f.read_bytes())
   check(dest,sid,int(y));seen.add((sid,y))
  except Exception as e:errors[f.name]=repr(e)
 if n!=len(seen) or step==0:
  r=pd.DataFrame(rows);r.to_csv(out/'official_check.csv',index=False)
  if diffs:pd.concat(diffs).to_csv(out/'differences.csv')
  msg=f'{len(seen)}/264 station-years, {len(seen)//8 if not rows else sum(r.groupby("station_id").size()==16)}/33 complete stations. '
  if rows:msg+=str(r[['pairs','different','missing_mismatch','absent_timestamp','both_blank']].sum().to_dict())
  (out/'STATUS.md').write_text('# Official Delhi hourly audit\nhttps://airquality.cpcb.gov.in/ccr/repository/data\n\n'+msg+'\n'+str(errors))
  with open('LIVE_TRAINING.txt','a') as log:print(datetime.datetime.now(),'CPCB',msg,file=log)
 if len(seen)==264 or '--watch' not in sys.argv:break
 time.sleep(5)
