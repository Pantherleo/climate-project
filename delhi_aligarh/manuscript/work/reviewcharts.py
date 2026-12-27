exec(open('manuscript/work/charts.py',encoding='utf8').read().split('fig,ax=plt.subplots(figsize=')[0].lstrip('\ufeff'))
import json
from matplotlib.patches import FancyBboxPatch
p=p/'review';p.mkdir(exist_ok=True)
mpl.rcParams.update({'font.size':9,'axes.titlesize':10,'axes.grid':False})
fig,ax=plt.subplots(figsize=(8,6.8));ax.axis('off');ax.set(xlim=(0,10),ylim=(0,10))
def box(x,y,w,t,c):
 ax.add_patch(FancyBboxPatch((x-w/2,y-.7),w,1.4,boxstyle='round,pad=.04,rounding_size=.11',fc=c,ec='#56728b'))
 ax.text(x,y,t,ha='center',va='center',fontsize=9.2)
for x,items in [(2.5,['Delhi   |   Hourly PM₂.₅ and PM₁₀\n33 monitors, Jan 2019–Jun 2026','Paired readings and flatline checks\nThree regions and weighted Delhi mean','2019–2023 fitting   •   2024 validation\nNine models and two benchmarks','Bayesian weights on validation forecasts\nIndependent hourly test in 2025–2026']), (7.5,['Aligarh   |   Sampled SO₂\nTwo-site archive, 2021–2023','Forecast series, 2022–2024\n275 dated means after deduplication','Chronological 80/20 splits\nSeven or fourteen previous samples','XGBoost and ConvLSTM2D\nErrors at sampled observations'])]:
 for j,t in enumerate(items):
  y=9.1-j*2;box(x,y,4.62,t,'#e4effb' if x<5 else '#e0f4ef')
  ax.annotate('',xy=(x,y-1.25),xytext=(x,y-.75),arrowprops=dict(arrowstyle='->',color=ink))
box(5,1.1,9.6,'Compare models within each monitoring regime\nDelhi checks include regional means, repeated seeds and 24-hour forecasts.','#f6eee1')
save(1)
Y=np.load(o/'inputs.npy');idx=pd.date_range('2019-01-01',periods=65712,freq='h')
names=[r+' '+l for r in ['R1','R2','R3','Delhi'] for l in labs]
x=pd.DataFrame(Y.transpose(1,0,2).reshape(-1,8),index=idx,columns=names).resample('D').mean()
C=x.corr();print('city',C.iloc[-1,-2],x.count().tolist());C.to_csv(p/'daily_correlations.csv')
fig,a=plt.subplots(figsize=(7.4,5.9),layout='constrained')
M=a.imshow(np.ma.masked_where(np.triu(np.ones((8,8)),1)>0,C),vmin=0,vmax=1,cmap='RdBu_r')
for i in range(8):
 for j in range(i+1):a.text(j,i,f'{C.iloc[i,j]:.2f}',color='white' if C.iloc[i,j]>.78 else ink,ha='center',va='center')
a.set(xticks=range(8),yticks=range(8),yticklabels=names);a.set_xticklabels(names,rotation=55,ha='right');fig.colorbar(M,ax=a,shrink=.8,label='Pearson r')
save(4)
fig,axs=plt.subplots(4,2,figsize=(8,8.4),layout='constrained',sharex=True,sharey='col')
for j,a in enumerate(axs.flat):
 a.plot(x.index,x.iloc[:,j],lw=.52,color=[ink,gold,teal,violet][j//2]);a.set_title(names[j]);a.grid(alpha=.18);a.set_ylabel('µg/m³');a.xaxis.set_major_locator(md.YearLocator(2));a.xaxis.set_major_formatter(md.DateFormatter('%Y'))
save(5)
met=pd.read_csv(o/'test_metrics.csv');models='ARIMA HW Prophet RF XGB CNN LSTM BiLSTM CNN_LSTM'.split()
pretty=[k.replace('_','–') for k in models]
def vals(j,m):return met[met.series=='Delhi_'+codes[j]].set_index('forecast').loc[models,m].values
fig,axs=plt.subplots(1,4,figsize=(9,4),sharey=True,layout='constrained')
for a,m in zip(axs,['MAE','RMSE','R2','MAPE_pct']):
 v=vals(0,m);a.barh(pretty,v,color=['#2a9d8f']*3+['#ef8734']*2+['#2775b6']*4);a.set_title({'R2':'R²','MAPE_pct':'MAPE (%)'}.get(m,m));a.set_xlim(0,v.max()*1.38);a.bar_label(a.containers[0],fmt='%.3f' if m=='R2' else '%.2f',fontsize=7.5,padding=2)
axs[0].invert_yaxis();save(6)
F=[pd.read_csv(o/f'Delhi_{k}_forecasts.csv.gz',index_col=0,parse_dates=True) for k in codes]
for num,ms in [(7,['BiLSTM','CNN_LSTM']),(8,['RF','XGB','selected']),(10,['CNN_LSTM','E4_bayes','selected'])]:
 g=F[int(num==10)].reindex(pd.date_range('2025-11-01',periods=24*14,freq='h'))
 fig,a=plt.subplots(figsize=(9,3.5 if num!=10 else 4.1),layout='constrained')
 for m,c,ls in zip(['actual']+ms,['#1b2435','#0072b2','#d75d1b','#008769'],['-','--',':','-.']):
  a.plot(g.index,g[m],label={'actual':'Observed','selected':'E8','E4_bayes':'E4'}.get(m,m.replace('_','–')),c=c,ls=ls,lw=1.18)
 a.xaxis.set_major_locator(md.DayLocator(interval=2));a.xaxis.set_major_formatter(md.DateFormatter('%d %b'));a.set_ylabel(labs[int(num==10)]+' (µg/m³)');a.set_xlabel('November 2025 (IST)');a.legend(ncol=4,loc='lower center',bbox_to_anchor=(.5,1),frameon=False);a.grid(alpha=.2);save(num)
lock=json.loads((o/'locked.json').read_text())
start(3.45)
for j,a in enumerate(axs[0]):
 g=F[j];v=np.linspace(0,1,101)
 for k,c in zip(['E3','E4','E7'],[ink,gold,teal]):
  item=lock['Delhi_'+codes[j]]['ensembles'][k];m,n=item['models'];w=item['weights']['bayes'][0]
  def loss(h):return np.sqrt(np.mean((h*g[m]+(1-h)*g[n]-g.actual)**2))
  a.plot(v,[loss(h) for h in v],c=c,label=k);a.scatter(w,loss(w),color=c,s=25)
 a.set(xlabel='Weight on first model',ylabel='Test RMSE (µg/m³)');a.legend(ncol=3,fontsize=8);a.grid(alpha=.2)
save(9)
fig,axs=plt.subplots(1,2,figsize=(9,4.4),layout='constrained')
for a,m in zip(axs,['RMSE','MAE']):
 for j,c in enumerate(['#2677b4','#e97831']):a.bar(np.arange(9)+.37*j-.185,vals(j,m),width=.37,color=c,label=labs[j])
 a.set_xticks(range(9),pretty,rotation=55,ha='right');a.set_ylabel(m+' (µg/m³)');a.legend(ncol=2,loc='upper center');a.set_ylim(0,1.19*vals(1,m).max())
save(11)
fig,a=plt.subplots(figsize=(9,3.6),layout='constrained')
for j,v in enumerate([[1.88888234,3.00283427],[2.10452832,3.25335653]]):
 bars=a.bar(np.arange(2)+.32*j-.16,v,width=.32,label=['XGBoost','ConvLSTM2D'][j],color=[teal,gold][j]);a.bar_label(bars,fmt='%.4f',padding=3)
a.set(xticks=[0,1],xticklabels=['MAE','RMSE'],ylim=(0,4),ylabel='SO₂ error (µg/m³)');a.legend(ncol=2,loc='upper left');save(14)

