from pathlib import Path
import shutil,gzip,json,hashlib
import pandas as pd,numpy as np
s=Path('delhi_aligarh')
s.mkdir(exist_ok=True)
def copy(p,target=None):
 p=Path(p)
 dest=s/(target or p)
 dest.parent.mkdir(parents=True,exist_ok=True)
 shutil.copyfile(p,dest)
for folder in ['colab','reports','reports/aligarh_512','reports/aligarh_cv','reports/aligarh_cv_safe','reports/aligarh_match','reports/aligarh_audit','reports/cpcb_check','reports/journal_audit']:
 for p in Path(folder).glob('*.py'):copy(p)
for name in ['alplots','charts','delhi_map','episodes','event','final_stats','reviewcharts']:
 copy('manuscript/work/'+name+'.py')
for p in Path('python_scripts').glob('*delhi*.py'):copy(p)
for f in ['stations.csv','coverage.csv','stations.geojson']:copy('data/delhi_pm/'+f)
for f in ['colab/regions/stations.csv','colab/regional_checked.npz','reports/cpcb_check/official_check.csv','reports/aligarh_cv_safe/README.md']:copy(f)
with open('data/delhi_pm/top33_hourly.csv','rb') as src,gzip.open(s/'data/delhi_pm/top33_hourly.csv.gz','wb',compresslevel=3) as dst:shutil.copyfileobj(src,dst)
for f in ['R','C','Mean','summary']:copy('reports/aligarh_512/'+f+'.csv')
audit=pd.read_csv('reports/aligarh_512/audit.csv')
audit[['date','station']+audit.filter(regex='^(SO2|NO2|PM10)_[0-9]$').columns.tolist()].to_csv(s/'data/aligarh_samples.csv',index=False)
for f in ['gas_pairs','gas_sensitivity','events','recomputed']:copy('reports/journal_audit/'+f+'.csv')
for f in ['daily','pearson','counts','common_hour_daily','common_hour_r','coordinate_review']:copy('reports/cpcb_check/pollutants/'+f+'.csv')
d=Path('reports/runs/delhi_local/7a1507667c67')
for p in (d/'independent').glob('*_forecasts.csv.gz'):copy(p,'results/hourly/'+p.name)
for p in (d/'extended').glob('pred_24_*.csv.gz'):copy(p,'results/midnight/'+p.name)
for f in ['locked.json','test_summary.csv','inputs.npy']:copy(d/'independent'/f,'results/hourly/'+f)
copy(d/'extended/summary.csv','results/midnight/summary.csv')
for f in ['comparison.csv','paired.csv','locked.json']:copy('reports/aligarh_cv/'+f)
for folder in ['aligarh_512','aligarh_cv']:
 for tag in Path('reports/'+folder).glob('*_*/predictions.csv'):
  copy(tag)
  for f in ['validation.csv','choice.json']:
   if tag.with_name(f).exists():copy(tag.with_name(f))
print(sum(f.stat().st_size for f in s.rglob('*') if f.is_file())//1000000)
