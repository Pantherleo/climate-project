from pathlib import Path
import csv,hashlib,datetime as dt
base=Path(__file__).resolve().parent
data=base.parents[1]/'data/delhi_pm'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
dest=base/'CPCB_top33_hourly.csv'
manifest={r['file']:r['sha256'] for r in csv.DictReader(open(base/'official_check.csv'))}
assert len(manifest)==264
with dest.open('w',newline='') as f:
 w=csv.writer(f)
 w.writerow('station_id datetime_ist pm25_ug_m3 pm10_ug_m3 source'.split())
 for s in csv.DictReader(open(data/'stations.csv')):
  if s['top33']!='1':continue
  sid=s['station_id']
  t=dt.datetime(2019,1,1)
  for year in range(2019,2027):
   p,=(base/'official').glob(f'Raw_Data_{year}_{sid}_*.csv')
   assert sha(p)==manifest[p.name]
   with p.open(encoding='utf-8-sig') as src:
    next(src)
    for line in src:
     ts,a,b,_=line.split(',',3)
     if ts>='2026-07-01':break
     assert str(t)==ts
     a,b=['' if x in ('NA','NaN','') else x for x in (a,b)]
     w.writerow([sid,ts,a,b,'CPCB' if a or b else ''])
     t+=dt.timedelta(hours=1)
  assert t==dt.datetime(2026,7,1)
print(sha(dest),sha(data/'top33_hourly.csv'))
