from ext_common import *
import zipfile
p=folder/'original_repeats.csv'
original=pd.read_csv(p)
assert len(original)==24 and original.max_replay_error.max()<.005
s=pd.read_csv(folder/'selected.csv')
f=pd.read_csv(folder/'summary.csv')
scores=pd.read_csv(folder/'metrics.csv')
traces=pd.read_csv(folder/'search.csv')
c=pd.read_csv(folder/'calibration.csv')
assert len(traces)==1280 and len(c)==256
assert np.all(np.diff(traces.iloc[:,5:].values,axis=1)<=1e-9)
assert np.isfinite(scores.select_dtypes('number')).all().all()
assert len(list((folder/'figures').glob('*.png')))==12
res=f[f.lead==24].copy()
res['gain_pct']=100*(1-res.robust/res.persistence)
notify('COMPLETE | 24h forecasts, 3-seed neural checks, seasonal and pooled optimisation\n'+res[['series','n','persistence','robust','pooled','gain_pct']].round(3).to_string(index=False))
notify('Results and figures: '+str(folder.resolve()))
with zipfile.ZipFile(d/'Delhi_extended_results.zip','w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
 for file in folder.rglob('*'):
    if file.is_file() and file.suffix in ['.pdf','.png','.jpg','.gz','.csv','.md','.txt'] or file.name=='frozen.json':z.write(file,file.relative_to(folder))
 for file in list(Path('colab').glob('ext_*.py'))+[Path('colab/repeat_hourly.py'),Path('colab/study.py')]:
    z.write(file,'scripts/'+file.name)
with zipfile.ZipFile(d/'Delhi_extended_results.zip') as z:assert z.testzip() is None
notify('Verified results archive: '+str((d/'Delhi_extended_results.zip').resolve()))
