import numpy as np,csv,zipfile,io
from pathlib import Path
from itertools import combinations
p=Path('colab')
out=p/'regions'
out.mkdir(exist_ok=True)
z=zipfile.ZipFile(Path.home()/'Downloads/pilot_results.zip')
for f in ['stations.csv','candidates.csv']:(out/f).write_bytes(z.read(f))
s=list(csv.DictReader(open(out/'stations.csv')))
r=np.array([int(a['region']) for a in s])
xy=np.array([[float(a['longitude']),float(a['latitude'])] for a in s])
D=np.linalg.norm((xy[:,None]-xy)*[97.7,111.2],axis=2)
def silhouette(labels):
 vals=[]
 for i,g in enumerate(labels):
    a=D[i,labels==g].sum()/((labels==g).sum()-1)
    b=min(D[i,labels==h].mean() for h in set(labels)-{g})
    vals.append((b-a)/max(a,b))
 return np.mean(vals)
rng=np.random.default_rng(42)
print('sizes',np.bincount(r),'sil',silhouette(r))
with zipfile.ZipFile(p/'delhi_dev.zip') as z:
 a=np.genfromtxt(z.open('hours.csv'),delimiter=',',skip_header=1,usecols=(2,3)).reshape(33,-1,2)
assert a.shape==(33,52608,2)
a[~np.isfinite(a).all(-1)]=np.nan
np.save(p/'raw.npy',a)
