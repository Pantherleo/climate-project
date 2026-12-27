import csv,json
from datetime import datetime,timedelta
from pathlib import Path
p=Path('data/delhi_pm')
sites=list(csv.DictReader(open(p/'stations.csv')))
geo=json.load(open(p/'stations.geojson'))['features']
assert len(sites)==len(geo)==len(set(s['station_id'] for s in sites))
dates=[str(datetime(2019,1,1)+timedelta(hours=i)) for i in range(int((datetime(2026,7,1)-datetime(2019,1,1)).total_seconds()/3600))]
assert dates[-1]=='2026-06-30 23:00:00'
with open(p/'all_hourly.csv') as f,open(p/'top33_hourly.csv') as g:
    assert next(f)==next(g)
    total=0
    last=len(dates)
    for j,(s,point) in enumerate(zip(sites,geo)):
        assert point['properties']['station_id']==s['station_id']
        x,y=point['geometry']['coordinates']
        assert 76.8<x<77.4 and 28.35<y<28.95
        n=0
        for date in dates:
            line=next(f)
            if j<33: assert line==next(g)
            sid,t,a,b,src=line.rstrip().split(',')
            assert sid==s['station_id'] and t==date
            assert bool(a or b)==bool(src)
            n+=bool(a and b)
        assert n==int(s['both_hours']) and n<=last
        last=n
        total+=n
        if j==32: print('top33',total,33*len(dates),total/(33*len(dates)))
    assert not f.read() and not g.read()
    print('all',len(sites),total,len(sites)*len(dates))
