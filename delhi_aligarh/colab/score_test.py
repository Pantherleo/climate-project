from study import *
lock=frozen();metrics=[];summary=[];frames={};spatial=[]
def measure(tag,label,y,p):
 e=p-y
 rmse=np.sqrt(np.mean(e**2))
 metrics.append([tag,label,len(e),rmse,np.mean(abs(e)),1-np.mean(e**2)/np.var(y),np.mean(e),100*np.mean(abs(e/y)),100*np.mean(2*abs(e)/(abs(p)+abs(y)))])
 return rmse
def paired(f,a,b):
 z=pd.DataFrame({'a':(f[a]-f.actual)**2,'b':(f[b]-f.actual)**2,'n':1})
 w=z.groupby((z.index-pd.Timestamp('2025-01-01')).days//7).sum().values
 sums=w[np.random.default_rng(42).integers(len(w),size=(2000,len(w)))].sum(1)
 return np.percentile(np.sqrt(sums[:,0]/sums[:,2])-np.sqrt(sums[:,1]/sums[:,2]),[2.5,97.5])
for tag in tags:
 l=lock[tag];q=l['chosen'];m=l['single']
 f,h=[pd.read_csv(out/(tag+'_'+mode+'.csv.gz'),index_col='time',parse_dates=True) for mode in ['stats','neural']]
 pd.testing.assert_frame_equal(f[h.columns[:3]],h.iloc[:,:3])
 f=f.join(h[models[5:]])
 assert f.index.min()>=pd.Timestamp('2025-01-01') and f.index.max()<pd.Timestamp('2026-07-01') and f.index.is_unique
 for key,item in l['ensembles'].items():
    for method,w in item['weights'].items():f[key+'_'+method]=f[item['models']].values@w
 rm={name:measure(tag,name,f.actual,f[name]) for name in f.columns[1:]}
 f['selected']=f[q+'_bayes']
 frames[tag]=f
 f.to_csv(out/(tag+'_forecasts.csv.gz'))
 s=rm[q+'_bayes']
 summary.append([tag,len(f),m,rm[m],q,' + '.join(l['ensembles'][q]['models']),rm['persistence'],rm[q+'_equal'],rm[q+'_exact'],s,100*(1-s/rm['persistence']),100*(1-s/rm[m]),*paired(f,'selected',m)])
for pm in ['PM25','PM10']:
 f=frames['Delhi_'+pm].copy()
 for key in ['actual','selected']:
    f['bottom_'+key]=sum(w*frames['R'+str(i)+'_'+pm][key] for i,w in enumerate([4,16,13],1))/33
 f=f.dropna()
 np.testing.assert_allclose(f.actual,f.bottom_actual,atol=1e-8)
 spatial.append([pm,len(f),*[np.sqrt(np.mean((f.actual-f[k])**2)) for k in ['selected','bottom_selected']],*paired(f,'bottom_selected','selected')])
 f[['actual','selected','bottom_selected']].to_csv(out/(pm+'_matched.csv.gz'))
pd.DataFrame(metrics,columns='series forecast hours RMSE MAE R2 bias MAPE_pct sMAPE_pct'.split()).to_csv(out/'test_metrics.csv',index=False)
pd.DataFrame(spatial,columns='pollutant hours direct bottom_up delta_low delta_high'.split()).to_csv(out/'spatial.csv',index=False)
s=pd.DataFrame(summary,columns='series hours single single_RMSE ensemble members persistence equal exact bayes skill_pct improvement_vs_single_pct delta_low delta_high'.split())
s.to_csv(out/'test_summary.csv',index=False)
live('Independent scoring complete. RMSE in ug/m3. Intervals compare Bayesian minus single.')
live(s.drop(columns=['members','equal','exact']).round(3).to_string(index=False))
live('Matched direct vs bottom-up forecasts saved. Preparing figures.')
print(spatial)
