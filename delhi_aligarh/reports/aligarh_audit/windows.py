from pathlib import Path
import sys,pandas as pd,numpy as np
P=Path('reports/aligarh_512');V=P.parent/'aligarh_cv';sys.path.insert(0,str(P.resolve()))
def inputs():
 for r in ['R','C','Mean']:
  d=pd.read_csv(P/(r+'.csv'),index_col=0)
  for pol in ['SO2','NO2','PM10']:
   tag=r+'_'+pol
   hist=pd.read_csv(P/tag/'predictions.csv',index_col=0)
   cv=pd.concat([pd.read_csv(V/tag/f,index_col=0) for f in ['validation.csv','predictions.csv']])
   for k,(first,last) in enumerate([('2023-01','2024'),('2022-07','2022-10'),('2022-10','2023-01'),('2023-01','2023-04'),('2023-04','2023-07'),('2023-07','2024')]):
    ix=d.index[(d.index>=first)&(d.index<last)];z=(cv if k else hist).loc[ix]
    np.testing.assert_allclose(z.actual,d.loc[ix,pol])
    X=np.stack([d[pol].loc[:day].iloc[-15:-1].values for day in ix])
    np.testing.assert_allclose(X[:,-1],z.Persistence)
    np.testing.assert_allclose(X[:,-7:].mean(1),z.Mean7)
    yield tag,k,V/tag/str(k) if k else P,d.loc[d.index<first,pol],X,z
