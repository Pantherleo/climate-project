from regions import *
import datetime
b=[]
for g in [1,2,3]:
 x=a[r==g]
 n=np.isfinite(x[:,:,0]).sum(0)
 v=np.nansum(x,0)/np.maximum(n[:,None],1)
 v[n<.75*len(x)]=np.nan
 b.append(v)
 print(g,np.isfinite(v[:43824,0]).mean())
np.savez_compressed(p/'regional.npz',y=np.stack(b).astype('float32'))
i,j=np.triu_indices(33,1)
labels=np.array([r]+[rng.permutation(r) for _ in range(999)])
same=labels[:,i]==labels[:,j]
with open(out/'validation.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['year','PM','corr_in','corr_out','cod_in','cod_out','p_corr','p_cod','pairs'])
 for yr in range(2019,2024):
    l,h=[(datetime.date(t,1,1)-datetime.date(2019,1,1)).days*24 for t in [yr,yr+1]]
    for m in range(2):
        x=a[:,l:h,m];res=[]
        for u,v in zip(i,j):
            q,t=x[[u,v]];mask=np.isfinite(q+t)&(q+t>0)
            q,t=q[mask],t[mask]
            res.append([np.corrcoef(q,t)[0,1],np.sqrt((((q-t)/(q+t))**2).mean())] if len(q)>=720 else [np.nan]*2)
        vals=[];ps=[]
        for k,d in enumerate(np.array(res).T):
            valid=np.isfinite(d);mat=same[:,valid];d=d[valid]
            within=(mat@d)/mat.sum(1);between=((~mat)@d)/(~mat).sum(1)
            diff=(within-between)*(-1 if k else 1)
            vals.extend([within[0],between[0]]);ps.append(np.mean(diff>=diff[0]))
        line=[yr,['2.5','10'][m],*np.round(vals,4),*ps,valid.sum()]
        w.writerow(line);print(line)
