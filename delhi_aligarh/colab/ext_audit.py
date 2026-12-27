from ext_bayes import *
p=folder/'frozen.json';assert hashlib.sha256(p.read_bytes()).hexdigest()==(folder/'sha256.txt').read_text()
lock=json.loads(p.read_text())
rows=[];metrics=pd.read_csv(folder/'metrics.csv');chosen=[]
for h in [1,24]:
 for i,t in enumerate(tags):
    rec=lock[f'{h}_{t}'];a,_=get(i,h);a=a.loc['2024']
    ss=season(a.index);counts=np.bincount(ss)
    pred=pd.read_csv(folder/f'pred_{h}_{t}.csv.gz',parse_dates=['target_IST']).set_index('target_IST')
    assert pred.index.is_monotonic_increasing and pred.index.is_unique
    pos=dates.get_indexer(pred.index)
    assert pos.min()>=52608 and (h==1 or (pred.index.hour==0).all())
    np.testing.assert_allclose(pred.actual,Y[i//2,pos,i%2])
    np.testing.assert_allclose(pred.persistence,Y[i//2,pos-h,i%2])
    check=metrics[(metrics.series==t)&(metrics.lead==h)&(metrics.season=='All')].set_index('model')
    for name in pred.columns[1:]:
        x=pred[name].values-pred.actual.values
        np.testing.assert_allclose([np.sqrt(np.mean(x*x)),np.mean(abs(x)),1-np.mean(x*x)/np.var(pred.actual)],check.loc[name,['RMSE','MAE','R2']].values.astype(float))
    for e,info in rec['sets'].items():
        for method in ['robust','pooled']:
            z=info[method];w=np.array(z['weights'])
            assert w.min()>=0 and np.isclose(sum(w),1)
            f=a[info['models']].values@w
            sq=(f-a.actual.values)**2
            rmse=np.sqrt([sq[ss==j].mean() for j in range(4)])
            np.testing.assert_allclose(z['loss'],max(rmse) if method=='robust' else np.sqrt(sq.mean()),rtol=1e-7)
            np.testing.assert_allclose(pred[e+'_'+method],pred[info['models']].values@w)
            rows.append([h,t,e,method,*counts,*rmse])
            if rec[method]==e:
                np.testing.assert_allclose(pred[method],pred[e+'_'+method])
                chosen.append([h,t,method,e,' + '.join(info['models']),*list(w)+[0.]*(3-len(w)),*check.loc[method,['hours','RMSE','MAE','R2','bias','MAPE_pct','sMAPE_pct']]])
pd.DataFrame(rows,columns=['lead','series','ensemble','method',*['n_'+k for k in seasons],*seasons]).to_csv(folder/'calibration_seasons.csv',index=False)
b=pd.DataFrame(chosen,columns='lead series objective ensemble members w1 w2 w3 n RMSE MAE R2 bias MAPE_pct sMAPE_pct'.split())
b.to_csv(folder/'selected.csv',index=False)
notify(f'Quality checks passed | {len(rows)} weight sets | {len(metrics)//5} overall metric rows independently recomputed')
print(b[(b.lead==24)&(b.objective=='robust')].round(3).to_string(index=False))
print('seed max replay error',pd.read_csv(folder/'replay.csv').max_error.max())
