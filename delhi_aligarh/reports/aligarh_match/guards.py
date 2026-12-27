from pathlib import Path
import tempfile,shutil
root=Path(__file__).resolve().parents[1]
v=root/'aligarh_cv';safe=root/'aligarh_cv_safe'
for name in ['basecv','nncv','common','calibrate','evaluate','plots']:
 s=(v/(name+'.py')).read_text(encoding='utf-8-sig')
 if name=='common':
  s=s.replace('o=Path(__file__).resolve().parent','code=Path(__file__).resolve().parent\nfrom guard import runfolder,seal,verify\no=runfolder(code)').replace("prior=o.parent/","prior=code.parent/")
 if name=='basecv':
  s=s.replace("if (folder/'base.csv').exists():continue","if verify(folder,tag,'base',n):continue").replace("  run(tag,k,folder,d,y,X,n)","  run(tag,k,folder,d,y,X,n)\n  seal(folder,tag,'base',n)")
 if name=='nncv':
  s=s.replace("if (f/'nn.csv').exists():continue","if verify(f,tag,'nn',n):continue").replace("  log(f'","  seal(f,tag,'nn',n)\n  log(f'")
 if name=='calibrate':
  s=s.replace("  a=pd.read_csv(f/", "  for part in ['base','nn']:\n   if not verify(f,tag,part,n):raise RuntimeError('Missing fold '+str(f))\n  a=pd.read_csv(f/")
  s=s.replace(' rec={};logs=[];weights=[]',""" if (o/'locked.json').exists():raise RuntimeError('Selection already saved. Use a fresh run identifier.')
 rec={};logs=[];weights=[]""")
 if name=='evaluate':
  s=s.replace("p=o/'locked.json';", """if (o/'comparison.csv').exists():raise RuntimeError('Scores already saved. Use a fresh run identifier.')
p=o/'locked.json';""")
 (safe/(name+'.py')).write_text(s,encoding='utf8')
for name in ['guard','test_guard']:
 shutil.copyfile(Path(__file__).with_name(name+'.py'),safe/(name+'.py'))

