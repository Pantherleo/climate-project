from guard import *
import tempfile
def fails(func):
 try:func()
 except RuntimeError:return
 raise AssertionError('Guard missed change')
with tempfile.TemporaryDirectory() as t:
 code=Path(t)/'code';code.mkdir();parent=code.parent/'aligarh_512';parent.mkdir()
 for name in ['prepare.py','neural.py','summary.csv','R.csv','C.csv','Mean.csv']:(parent/name).write_text('test')
 os.environ['ALIGARH_RUN']='../bad';fails(lambda:runfolder(code))
 os.environ['ALIGARH_RUN']='test'
 folder=runfolder(code)/'R_NO2'/'1';folder.mkdir(parents=True)
 for part in ['base','nn']:
  check=lambda:verify(folder,'R_NO2',part,104)
  assert not check()
  files=paths(folder,'R_NO2',part);files[0].write_text('unsealed');fails(check)
  for p in files:p.write_text('abc')
  seal(folder,'R_NO2',part,104);assert check()
  fails(lambda:verify(folder,'R_NO2',part,128))
  files[-1].write_text('change');fails(check)
  files[-1].unlink();fails(check)
 (parent/'R.csv').write_text('different');fails(lambda:runfolder(code))
 (parent/'R.csv').write_text('test');(code/'new.py').write_text('changed');fails(lambda:runfolder(code))
print('Guard tests passed. No training.')
