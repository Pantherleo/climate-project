from pathlib import Path
import pandas as pd, zipfile, numpy as np
out=Path('reports/cpcb_check')
st=pd.read_csv('data/delhi_pm/stations.csv').query('top33==1')
grid=pd.date_range('2019-01-01','2026-07-01',inclusive='left',freq='h')
d=pd.read_csv('data/delhi_pm/top33_hourly.csv',parse_dates=['datetime_ist'])
assert len(st)==33 and set(d.station_id)==set(st.station_id) and set(d.source.dropna())=={'CPCB'}
z=zipfile.ZipFile('data/raw/delhi_cpcb.zip')
rows=[]
for i,s in enumerate(st.itertuples(),1):
 a=d[d.station_id==s.station_id].set_index('datetime_ist').sort_index()[['pm25_ug_m3','pm10_ug_m3']]
 assert a.index.equals(grid)
 files=[f for f in z.namelist() if '2019/'<=f<'2027/' and '/'+s.station_id+'_' in f]
 b=pd.concat([pd.read_csv(z.open(f),usecols=[0,1,2],parse_dates=[0],index_col=0) for f in files])
 assert b.columns[0].startswith('PM2.5 ') and b.columns[1].startswith('PM10 ') and b.index.is_unique
 b=b.reindex(grid)
 for j,p in enumerate(['PM2.5','PM10']):
  x=a.iloc[:,j]; y=b.iloc[:,j]; y=y.where(np.isfinite(y)&(y>=0))
  rows.append(dict(station_id=s.station_id,station=s.station,pollutant=p,hours=len(x),present=x.count(),missing=x.isna().sum(),archive_value_differences=((x!=y)&x.notna()&y.notna()).sum(),archive_missing_differences=(x.isna()!=y.isna()).sum(),official_pairs_checked=0))
 pd.DataFrame(rows).to_csv(out/'archive_check.csv',index=False)
 (out/'STATUS.md').write_text(f'# Delhi verification\n\nLocal archive checked for {i}/33 stations. Independent government records pending. No retraining.\n')
print(pd.DataFrame(rows).groupby('pollutant').sum(numeric_only=True).to_string())
