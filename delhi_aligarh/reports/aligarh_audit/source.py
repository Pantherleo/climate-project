from pathlib import Path
import openpyxl,hashlib,calendar,datetime as dt,pandas as pd,numpy as np,re
P=Path('reports/aligarh_512');V=P.parent/'aligarh_cv'
for p in [P,V]:
 bad=[]
 for line in (p/'manifest.txt').read_text().splitlines():
  h,name=line.split(' ',1);q=(p if p==P else p.parent)/name
  if not q.exists() or hashlib.sha256(q.read_bytes()).hexdigest()!=h:bad.append(name)
 print(p,'manifest discrepancies',len(bad),bad[:3])
src=Path.home()/'Documents/DATA Analysis Aligarh(AutoRecovered).xlsx'
assert hashlib.sha256(src.read_bytes()).hexdigest()==(P/'source.sha256').read_text().strip()
w=openpyxl.load_workbook(src,data_only=False)
records=[];missing=[];issues=[]
for sheet in list(w)[:3]:
 for ix,r in enumerate(sheet.values,1):
  v=r[0]
  if 'Monitoring' in str(v):
   year=int(re.search(r'202[123]',sheet.title)[0]);month=next(i for i in range(1,13) if calendar.month_name[i] in v)
   code='R' if 'Residential' in v else 'C'
  if not isinstance(v,dt.datetime) and not re.match(r'^\d+[/.-]',str(v)):
   if sum(isinstance(z,(int,float)) for z in r[1:20])>=10:missing.append((sheet.title,ix))
   continue
  day=v.month if isinstance(v,dt.datetime) else int(v.split('/')[0])
  date=dt.date(year,month,day).isoformat()
  vals=[]
  for ii,j,letters in [(1,7,'BG'),(9,15,'JO'),(17,20,'RT')]:
   raw=r[ii:j];assert all(isinstance(z,(int,float)) and z>=0 for z in raw)
   vals.append(sum(raw)/len(raw))
   for off,op in [(0,'MAX'),(1,'AVERAGE')]:
    if r[j+off]!=f'={op}({letters[0]}{ix}:{letters[1]}{ix})':issues.append((sheet.title,ix,r[j+off]))
  records.append([code,date,*vals])
print('skipped',missing,'formula issues',len(issues))
df=pd.DataFrame(records,columns=['site','date','SO2','NO2','PM10'])
assert len(df)==512
a,b=[df[df.site==s].set_index('date').iloc[:,1:] for s in ['R','C']]
for name,z in [('R',a),('C',b),('Mean',a.add(b).dropna()/2)]:
 old=pd.read_csv(P/(name+'.csv'),index_col=0)
 assert old.index.equals(z.index)
 np.testing.assert_allclose(old[z.columns],z)
 print(name,len(z),old.query("phase=='test'").gap_days.value_counts().to_dict())
print('commercial-only',list(b.index.difference(a.index)))
print('identical',a.eq(b.reindex(a.index)).sum().to_dict())
print('2023 July',[(j,w.worksheets[2].cell(j,1).value,str(w.worksheets[2].cell(j,2).value)[:14]) for j in range(83,92)])
