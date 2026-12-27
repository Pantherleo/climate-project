from pathlib import Path
import numpy as np,pandas as pd,json,hashlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path('reports/runs/delhi_local/7a1507667c67')
e=root/'extended';i=root/'independent';out=Path('reports/delhi_final');out.mkdir(exist_ok=True)
Y=np.load(i/'inputs.npy')
d=pd.date_range('2019-01-01',periods=Y.shape[1],freq='h')
lock=json.loads((e/'frozen.json').read_text())
for p,q in [(e/'frozen.json',e/'sha256.txt'),(i/'locked.json',i/'locked.sha256')]:
 assert hashlib.sha256(p.read_bytes()).hexdigest()==q.read_text().strip()
M=pd.read_csv('reports/delhi_sensitivity/all_metrics.csv')
M=M[M.variant=='original']
seasons=['DJF','MAM','JJAS','ON']
def season(x):return np.array(seasons)[np.array([0,0,1,1,1,2,2,2,2,3,3,0])[x.month-1]]
def rm(x):return np.sqrt(np.mean(x*x))
def ci(a,b):
 w=pd.DataFrame(dict(a=a*a,b=b*b,n=1)).groupby((a.index-pd.Timestamp('2025-01-01')).days//7).sum().values
 v=w[np.random.default_rng(42).integers(len(w),size=(2000,len(w)))].sum(1)
 return np.percentile(np.sqrt(v[:,0]/v[:,2])-np.sqrt(v[:,1]/v[:,2]),[2.5,97.5])
C=[];P=[];H=[];L=[]
for k,r in enumerate(['R1','R2','R3','Delhi']):
 for j,p in enumerate(['PM25','PM10']):
  t=r+'_'+p;s=pd.Series(Y[k,:,j],index=d)
  threshold=s.loc[:'2023'].quantile(.9)
  z=np.load(e/(t+'_prophet.npz'));ix=z['positions'];dates=d[ix]
  er=pd.Series(z['pred']-s.iloc[ix].values,index=dates).loc['2024']
  u=lock['24_'+t]
  for h in [1,24]:
   a=pd.read_csv(i/(t+'_forecasts.csv.gz') if h==1 else e/f'pred_24_{t}.csv.gz',index_col=0,parse_dates=True)
   m=M[(M.series==t)&(M.lead==h)]
   sel=m[m.selected].iloc[0]
   a['ens']=a.selected if h==1 else a.robust
   ok=s.notna()&s.shift(h).notna()&s.shift(24).notna()&s.ffill(limit=2).shift(h).rolling(24).count().eq(24)
   if h==24:ok=ok[d.hour==0]
   ok=ok.loc['2025':]
   assert a.index.equals(ok[ok].index)
   np.testing.assert_allclose(a.actual,s[a.index])
   if h==24:np.testing.assert_allclose(a.Prophet,z['pred'][dates.year>=2025])
   if j==0:
    b=pd.DataFrame(dict(possible=1,observed=s[ok.index].notna(),eligible=ok))
    for unit,group in [('month',ok.index.strftime('%Y-%m')),('season',season(ok.index)),('all',['all']*len(ok))]:
     for key,x in b.groupby(group):
      C.append([r,h,unit,key,len(x),x.observed.sum(),x.eligible.sum(),100*x.eligible.mean()])
   ep=a.Prophet-a.actual;ee=a.ens-a.actual
   P.append([t,h,sel.model,len(a),rm(a.persistence-a.actual),rm(ep),rm(ee),rm(ep)-rm(ee),*ci(ep,ee),er.groupby(season(er.index)).apply(rm).max() if h==24 else None,u['sets'][u['robust']]['robust']['loss'] if h==24 else None])
   for model in ['persistence','seasonal','ARIMA','HW','Prophet','RF','XGB','CNN','LSTM','BiLSTM','CNN_LSTM','ens']:
    err=a[model]-a.actual
    assert abs(rm(err)-m[m.model==(sel.model if model=='ens' else model)].RMSE.iloc[0])<1e-4
    for subset,mask in [('all',a.actual.notna()),('high',a.actual>=threshold),('lower',a.actual<threshold)]+[(x,season(a.index)==x) for x in seasons]:
     v=err[mask];y=a.actual[mask]
     H.append([t,h,model,subset,threshold,len(v),rm(v),abs(v).mean(),v.mean(),1-(v*v).sum()/((y-y.mean())**2).sum()])
def save(rows,cols,name):
 df=pd.DataFrame(rows,columns=cols.split());df.to_csv(out/(name+'.csv'),index=False);return df
c=save(C,'area lead unit period possible observed eligible pct','coverage')
b=save(P,'series lead id n persistence Prophet ensemble delta low high calProphet calEns','paired')
g=save(H,'series lead model subset threshold n RMSE MAE bias R2','metrics')
s=pd.read_csv(e/'original_repeats.csv')
v=s.pivot(index=['series','model'],columns='seed',values='RMSE')
v['mean']=v.mean(axis=1);v['SD']=v[[42,43,44]].std(axis=1);v.to_csv(out/'seeds.csv')
print(b[b.lead==24].round(3).to_string(index=False))
print(g.query("series.str.startswith('Delhi') and model=='ens' and subset in ['high','lower']").round(2).to_string(index=False))
print(c.query("area=='Delhi' and unit=='season'").round(2).to_string(index=False))
print(v.iloc[:2])
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
def finish(name):
 plt.savefig(out/(name+'.png'),dpi=300);plt.close()
blue,teal,orange='#25496C','#008079','#C05221'
fig,axes=plt.subplots(1,2,figsize=(8.3,3.25),layout='constrained')
for ax,(p,label) in zip(axes,[('PM25','PM₂.₅'),('PM10','PM₁₀')]):
 df=b[b.series=='Delhi_'+p]
 for n,(col,color,title) in enumerate([('persistence',blue,'Persistence'),('Prophet',orange,'Prophet'),('ensemble',teal,'Selected ensemble')]):
  bars=ax.bar(np.arange(2)+(n-1)*.28,df[col],.265,color=color,label=title)
  ax.bar_label(bars,fmt='%.1f',fontsize=9,padding=2)
 ax.set_xticks([0,1],['1 h','24 h']);ax.set_title(label);ax.set_ylim(0,df.persistence.max()*1.21)
axes[0].set_ylabel('RMSE (µg/m³)');fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=3,frameon=False)
finish('horizons')
fig,ax=plt.subplots(figsize=(8.3,3.1),layout='constrained')
for h,col,mark in [(1,blue,'o'),(24,orange,'s')]:
 df=c.query("area=='Delhi' and unit=='month' and lead==@h")
 x=np.arange(len(df))
 if h==1:ax.plot(x,100*df.observed/df.possible,'--',color=teal,label='Observed hourly target')
 ax.plot(x,df.pct,marker=mark,color=col,label='Eligible hourly' if h==1 else 'Eligible midnight',ms=4)
ax.set_xticks(x,[pd.Timestamp(w+'-01').strftime('%b') for w in df.period]);ax.set(ylim=(0,105),ylabel='Coverage (%)')
ax.axvline(11.5,color='grey',ls=':');ax.text(5,6,'2025');ax.text(14,6,'2026')
ax.legend(loc='lower center',bbox_to_anchor=(.5,1),ncol=3,frameon=False)
finish('availability')
fig,axes=plt.subplots(1,2,figsize=(8.3,3.2),layout='constrained')
for ax,(p,label) in zip(axes,[('PM25','PM₂.₅'),('PM10','PM₁₀')]):
 df=g[(g.series=='Delhi_'+p)&(g.model=='ens')]
 for k,(sub,col,title) in enumerate([('lower',blue,'Below training P90'),('high',orange,'At or above training P90')]):
  bars=ax.bar(np.arange(2)+(k-.5)*.36,df[df.subset==sub].bias,.34,color=col,label=title)
  ax.bar_label(bars,fmt='%.1f',padding=2)
 ax.axhline(0,color='grey',lw=.6);ax.set_xticks([0,1],['1 h','24 h']);ax.set_title(label);ax.margins(y=.22)
axes[0].set_ylabel('Mean forecast error (µg/m³)');fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=2,frameon=False)
finish('bias')
