import csv, json, zipfile, re, math, gzip
from datetime import datetime, timedelta, timezone
from pathlib import Path
from collections import defaultdict, Counter
raw=Path('data/raw')
out=Path('data/delhi_pm')
out.mkdir(exist_ok=True)
ist=timezone(timedelta(hours=5,minutes=30))
start=datetime(2019,1,1)
hours=[str(start+timedelta(hours=i)) for i in range((datetime(2026,7,1)-start).days*24)]
index={t:i for i,t in enumerate(hours)}
def norm(s): return re.sub('[^a-z0-9]','',s.lower().replace('imd lodhi','lodhi'))
points={(norm(f['properties']['name'].split(', Delhi')[0]),f['properties']['agency'].strip()):f['geometry']['coordinates'] for f in json.loads((raw/'delhi_points.geojson').read_text())['features']}
points['nsitdwarka','CPCB']=[77.0325413,28.60909]
stations={}
records=defaultdict(dict)
def number(s):
    if s in ('NA','','NaN'): return ''
    v=float(s)
    return s if math.isfinite(v) and v>=0 else ''
with zipfile.ZipFile(raw/'delhi_cpcb.zip') as z:
    for file in z.namelist():
        if not '2019/'<=file<'2027/': continue
        sid,name,agency=re.fullmatch(r'\d+/(site_\d+)_(.+)_Delhi_(\w+)_1Hr.csv',file).groups()
        lon,lat=points[norm(name),agency]
        stations[sid]=[name.replace('_',' '),agency,lat,lon,'CPCB archive']
        d=records[sid]
        with z.open(file) as f:
            next(f)
            for line in f:
                t,a,b,_=line.decode().split(',',3)
                if t not in index:
                    assert t>hours[-1],t
                    continue
                pair=number(a),number(b)
                if any(pair):
                    assert index[t] not in d
                    d[index[t]]=(*pair,'CPCB')
print('CPCB',len(stations),sum(map(len,records.values())),flush=True)
paths=defaultdict(list)
for key in Path('python_scripts/delhi_keys.txt').read_text().splitlines():
    path=raw/'delhi_archive'/key.split('/')[-1]
    assert path.exists(),path
    paths[path.name.split('-')[1]].append(path)
for r in csv.DictReader(open(raw/'openaq_stations.csv')):
    loc=r['location_id']
    if loc not in paths: continue
    name=r['site']
    sid='site_1422' if name=='Dwarka-Sector 8' else 'oa_'+loc
    acc=defaultdict(dict)
    for p in sorted(paths[loc]):
        with gzip.open(p,'rt',encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                k=row['parameter']
                if k not in ('pm25','pm10'): continue
                assert row['units'] in ('µg/m³','ug/m3','μg/m³'),row
                t=datetime.fromisoformat(row['datetime']).astimezone(ist).replace(tzinfo=None)
                i=(t-start)//timedelta(hours=1)
                if 0<=i<len(hours) and (sid!='site_1422' or t.year<2026) and number(row['value']):
                    acc[i,k][t]=float(row['value'])
    def avg(v): return round(sum(v.values())/len(v),4) if v else ''
    if acc:
        stations.setdefault(sid,[name,r['agency'],float(r['lat']),float(r['lon']),'OpenAQ'])
        for i in {j for j,k in acc}:
            records[sid][i]=(avg(acc[i,'pm25']),avg(acc[i,'pm10']),'OpenAQ')
    print(name,loc,len(acc),flush=True)
def counts(vals):
    c=Counter((a!='',b!='') for a,b,s in vals)
    return [c[1,1]+c[1,0],c[1,1]+c[0,1],c[1,1]]
ranked=sorted(stations,key=lambda s:(-counts(records[s].values())[2],s))
features=[]
header='rank,station_id,station,agency,latitude,longitude,source,first_any_ist,last_any_ist,pm25_hours,pm10_hours,both_hours,both_pct,top33'.split(',')
with open(out/'stations.csv','w',newline='') as meta, open(out/'coverage.csv','w',newline='') as cov, open(out/'all_hourly.csv','w',newline='') as full,open(out/'top33_hourly.csv','w',newline='') as sub:
    m,c,w,v=map(csv.writer,[meta,cov,full,sub])
    m.writerow(header)
    c.writerow(['station_id','year','expected_hours','pm25_hours','pm10_hours','both_hours'])
    for writer in [w,v]: writer.writerow(['station_id','datetime_ist','pm25_ug_m3','pm10_ug_m3','source'])
    for rank,sid in enumerate(ranked,1):
        d=records[sid]
        stats=counts(d.values())
        name,agency,lat,lon,src=stations[sid]
        if sid=='site_1422': src='OpenAQ until 2025 / CPCB 2026'
        row=[rank,sid,name,agency,lat,lon,src,hours[min(d)],hours[max(d)],*stats,round(stats[-1]*100/len(hours),3),int(rank<=33)]
        m.writerow(row)
        features.append(dict(type='Feature',geometry=dict(type='Point',coordinates=[lon,lat]),properties=dict(zip(header,row))))
        for year in range(2019,2027):
            lo=index[f'{year}-01-01 00:00:00']
            hi=index.get(f'{year+1}-01-01 00:00:00',len(hours))
            c.writerow([sid,year,hi-lo,*counts(d[i] for i in range(lo,hi) if i in d)])
        for i,t in enumerate(hours):
            r=(sid,t,*d.get(i,('','','')))
            w.writerow(r)
            if rank<=33: v.writerow(r)
(out/'stations.geojson').write_text(json.dumps(dict(type='FeatureCollection',features=features),indent=2))
print(len(ranked),len(hours))
