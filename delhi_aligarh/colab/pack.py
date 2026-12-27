import csv,zipfile,io,json,hashlib
from pathlib import Path
src=Path('data/delhi_pm')
dest=Path('colab')
from collections import Counter
counts=Counter()
with open(src/'coverage.csv',newline='') as cov:
    for row in csv.DictReader(cov):
        if 2019 <= int(row['year']) <= 2023:
            counts[row['station_id']]+=int(row['both_hours'])
panel=set(sorted(counts,key=lambda sid:(-counts[sid],sid))[:33])
if len(panel)!=33:
    raise ValueError('Expected 33 stations from development-period coverage')
with zipfile.ZipFile(dest/'delhi_dev.zip','w',zipfile.ZIP_DEFLATED) as z:
    with z.open('stations.csv','w') as f:
        with io.TextIOWrapper(f) as t:
            w=csv.writer(t)
            w.writerow(['station_id','station','latitude','longitude'])
            for r in csv.DictReader(open(src/'stations.csv')):
                if r['station_id'] in panel:w.writerow([r[k] for k in ['station_id','station','latitude','longitude']])
    with z.open('hours.csv','w') as f,open(src/'all_hourly.csv','rb') as rows:
        f.write(next(rows))
        for line in rows:
            sid,stamp,_=line.split(b',',2)
            if sid.decode() in panel and b'2019'<=stamp[:4]<=b'2024': f.write(line)
digest=hashlib.sha256((dest/'delhi_dev.zip').read_bytes()).hexdigest()
print(digest)
