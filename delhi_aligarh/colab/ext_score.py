from ext_bayes import *
p=folder/'frozen.json'
assert hashlib.sha256(p.read_bytes()).hexdigest()==(folder/'sha256.txt').read_text()
lock=json.loads(p.read_text())
rows=[];summary=[];spatial=[];scores=[];frames={}
def report(h,t,a):
 ss=season(a.index)
 for n in a.columns[1:]:
    err=(a[n]-a.actual).values
    for j,part in enumerate(seasons+['All']):
        k=ss==j if j<4 else np.ones(len(a),bool)
        e=err[k];act=a.actual.values[k]
        assert len(e)>0 and np.isfinite(e).all()
        rows.append([h,t,n,part,len(e),np.sqrt(np.mean(e**2)),np.mean(abs(e)),np.mean(e**2),1-np.mean(e**2)/np.var(act),np.mean(e),100*np.mean(abs(e/act)),200*np.mean(abs(e)/(abs(e+act)+abs(act)))])
def paired(a,l,r):
 w=pd.DataFrame({'l':(a[l]-a.actual)**2,'r':(a[r]-a.actual)**2,'n':1}).groupby((a.index-pd.Timestamp('2025-01-01')).days//7).sum().values
 b=w[np.random.default_rng(42).integers(len(w),size=(2000,len(w)))].sum(1)
 return np.percentile(np.sqrt(b[:,0]/b[:,2])-np.sqrt(b[:,1]/b[:,2]),[2.5,97.5])
for h in [24,1]:
 for i,t in enumerate(tags):
    a,_=get(i,h);rec=lock[f'{h}_{t}']
    for e,item in rec['sets'].items():
        x=a[item['models']].values
        a[e+'_equal']=x.mean(1)
        for method in ['robust','pooled']:
            a[e+'_'+method]=x@item[method]['weights']
            a[e+'_'+method+'_exact']=x@item[method]['exact']
    for key in ['robust','pooled']:a[key]=a[rec[key]+'_'+key]
    a['pooled_same_members']=a[rec['robust']+'_pooled']
    a=a.loc['2025':].copy()
    assert a.index.max()<=pd.Timestamp('2026-06-30 23:00') and a.index.is_unique
    a.index.name='target_IST'
    report(h,t,a)
    frames[h,t]=a
    a.to_csv(folder/f'pred_{h}_{t}.csv.gz')
    def rm(m):
        e=(a[m]-a.actual)**2
        return np.sqrt(e.mean()),np.sqrt(e.groupby(season(a.index)).mean().max())
    summary.append([h,t,len(a),rec['robust'],rec['pooled'],rm('persistence')[0],*rm('robust'),*rm('pooled'),*rm('pooled_same_members'),*paired(a,'robust','pooled')])
    for m in families[2]:
        v=[rm(m+str(seed))[0] for seed in [42,43,44]]
        scores.append([h,t,m,*v,np.mean(v),np.std(v,ddof=1),rm(m)[0]])
 for pm in ['PM25','PM10']:
    a=frames[h,'Delhi_'+pm][['actual','robust','pooled']].copy()
    for key in ['actual','robust','pooled']:
        a['regional_'+key]=sum(w*frames[h,f'R{j}_{pm}'][key] for j,w in enumerate([4,16,13],1))/33
    a=a.dropna();np.testing.assert_allclose(a.actual,a.regional_actual,atol=1e-8)
    for key in ['robust','pooled']:
        spatial.append([h,pm,key,len(a),*[np.sqrt(((a[k]-a.actual)**2).mean()) for k in [key,'regional_'+key]],*paired(a,'regional_'+key,key)])
def export(data,cols,name):
 f=pd.DataFrame(data,columns=cols.split());f.to_csv(folder/(name+'.csv'),index=False);return f
export(rows,'lead series model season hours RMSE MAE MSE R2 bias MAPE_pct sMAPE_pct','metrics')
export(scores,'lead series model seed42 seed43 seed44 mean_RMSE sd_RMSE average_prediction_RMSE','seeds')
export(spatial,'lead pm method n direct regional low high','spatial')
f=export(summary,'lead series n robust_id pooled_id persistence robust worst_robust pooled worst_pooled pooled_same worst_pooled_same low high','summary')
notify('Extended test RMSE | lead in hours | worst = highest seasonal RMSE\n'+f.iloc[:,:10].round(3).to_string(index=False))
