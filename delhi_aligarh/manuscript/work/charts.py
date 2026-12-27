from pathlib import Path
import pandas as pd,numpy as np,matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt, matplotlib.dates as md
from matplotlib.ticker import MaxNLocator
d=Path('reports/runs/delhi_local/7a1507667c67')
o=d/'independent';e=d/'extended'
p=Path('manuscript/work')
ink='#18354c';gold='#b7481b';teal='#007967';violet='#755095'
mpl.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#a0acb3','axes.labelcolor':ink,'text.color':ink,'axes.titleweight':'bold','axes.titlesize':10,'axes.titlelocation':'left','lines.linewidth':1.5,'legend.frameon':False})
labs=['PM₂.₅','PM₁₀'];codes=['PM25','PM10']
def start(h=3,n=1):
 global fig,axs
 fig,axs=plt.subplots(n,2,figsize=(7.7,h),squeeze=False,layout='constrained')
 for k,ax in enumerate(axs[0]):ax.set_title('('+chr(97+k)+')  '+labs[k])
def save(num):
 fig.savefig(p/f'fig{num}.png',dpi=400,bbox_inches='tight',pad_inches=.06);plt.close(fig)
fig,ax=plt.subplots(figsize=(7.8,3.22))
ax.axis('off');ax.set_xlim(0,1);ax.set_ylim(-.04,1.06)
for y,label in zip([.97,.735,.5,.265,.03],['Hourly PM₂.₅ and PM₁₀ from 33 monitors   •   January 2019–June 2026','Three regional means   →   fixed-weight Delhi concentration','Fit nine models per series   •   retain persistence and seasonal benchmarks','Select by validation RMSE   →   estimate non-negative ensemble weights','Compare regional, direct and bottom-up forecasts on matched test hours']):
 ax.add_patch(plt.Rectangle((.005,y-.079),.99,.158,facecolor=ink if y in [.97,.03] else '#e7f3f1'))
 ax.text(.5,y,label,ha='center',va='center',color='white' if y in [.97,.03] else ink,fontsize=10)
 if y>.05:ax.annotate('',(.5,y-.157),(.5,y-.076),arrowprops=dict(arrowstyle='->',color=teal,lw=1.3))
save(1)
sites=pd.read_csv('colab/regions/stations.csv')
start(3.55)
a,b=axs[0];a.set_title('(a)  Monitoring sites');b.set_title('(b)  Within-region correlation gain')
for g,c,mark in zip([1,2,3],[gold,teal,violet],['^','o','s']):
 x=sites[sites.region==g];a.scatter(x.longitude,x.latitude,s=33,c=c,label=f'R{g}  (n = {len(x)})',marker=mark,edgecolors='white',linewidth=.45)
a.set_aspect(111.2/97.7);a.legend(fontsize=8,loc='upper left');a.set(xlabel='Longitude (°E)',ylabel='Latitude (°N)',xlim=(76.90,77.35),ylim=(28.44,28.86));a.grid(alpha=.14);a.set_axisbelow(True)
z=pd.read_csv('colab/regions/validation.csv')
for j,k in enumerate([2.5,10]):
 x=z[z.PM==k];b.plot(x.year,x.corr_in-x.corr_out,marker='os'[j],c=[ink,gold][j],label=labs[j])
b.set(xticks=range(2019,2024),ylim=(0,.05),ylabel='Mean within minus between correlation',xlabel='Year');b.legend(ncol=2,loc='lower center');b.grid(alpha=.2)
save(2)
Y=np.load(o/'inputs.npy');idx=pd.date_range('2019-01-01',periods=65712,freq='h')
start(4,2)
for j in range(2):
 for i,n in enumerate(['R1','R2','R3','Delhi']):
    x=pd.Series(Y[i,:,j],index=idx)
    for k,v in enumerate([x.groupby(idx.month).mean(),x.groupby(idx.hour).mean()]):
        ax=axs[k,j];ax.plot(v.index,v.values,color=[gold,teal,violet,ink][i],ls=['-','--','-.','-'][i],lw=2.2 if i==3 else 1.25,label=n)
        ax.set_ylabel('µg/m³')
        if k==0:ax.set(xticks=[1,3,5,7,9,11],xticklabels=['Jan','Mar','May','Jul','Sep','Nov'])
        else:ax.set(xticks=[0,4,8,12,16,20,23],xlabel='Hour (IST)')
    if i==3:print('months',x.groupby(idx.month).mean().round(1).tolist(),'n',x.count(),'mean',x.mean())
axs[0,0].legend(ncol=2,fontsize=7,loc='upper center')
save(3)
start(3.1)
for j,k in enumerate(codes):
 a=axs[0,j];x=pd.read_csv(o/f'Delhi_{k}_forecasts.csv.gz',index_col=0,parse_dates=True)
 a.scatter(x.actual,x.selected,s=5,alpha=.23,color=teal,lw=0)
 v=max(x.actual.max(),x.selected.max())*1.04
 a.plot([0,v],[0,v],ls='--',c=gold,lw=1.1);a.set(xlim=(0,v),ylim=(0,v),xlabel='Observed (µg/m³)',ylabel='Forecast (µg/m³)',aspect='equal')
save(4)
start(2.65)
s=pd.read_csv(o/'test_summary.csv')
for j,k in enumerate(codes):
 a=axs[0,j];x=s.iloc[j::2];v=x.bayes-x.single_RMSE
 a.axvline(0,color=gold,ls='--',lw=1)
 a.errorbar(v,range(4),xerr=[v-x.delta_low,x.delta_high-v],fmt='o',color=ink,capsize=4);a.set(yticks=range(4),yticklabels=['R1','R2','R3','Delhi'],ylim=(3.55,-.55),xlabel='Difference in RMSE (µg/m³)');a.grid(axis='x',alpha=.2)
save(5)
start(3.55,2)
for j,k in enumerate(codes):
 x=pd.read_csv(e/f'pred_24_Delhi_{k}.csv.gz',index_col=0,parse_dates=True)
 for i,mo in enumerate([1,11]):
    a=axs[i,j];f=x.reindex(pd.date_range(pd.Timestamp(2025,mo,1),periods=35))
    a.plot(f.actual,color=ink,marker='.',label='Observed');a.plot(f.robust,color=gold,marker='.',label='Forecast')
    a.set_ylabel('µg/m³');a.xaxis.set_major_locator(md.DayLocator(interval=9));a.xaxis.set_major_formatter(md.DateFormatter('%d %b'))
axs[0,0].legend(fontsize=7,ncol=2,loc='upper right')
save(6)
start(2.75)
s=pd.read_csv(e/'metrics.csv')
for j,k in enumerate(codes):
 a=axs[0,j];v=s[(s.lead==24)&(s.season!='All')&(s.model=='robust')&s.series.str.endswith(k)]
 V=v.RMSE.values.reshape(4,4)
 a.imshow(V,cmap='GnBu',aspect='auto');a.set(yticks=range(4),yticklabels=['R1','R2','R3','Delhi'],xticks=range(4),xticklabels=['Winter','Pre','Monsoon','Post'])
 for (u,w),n in np.ndenumerate(V):a.text(w,u,f'{n:.1f}',ha='center',va='center',color='white' if n>V.min()+np.ptp(V)*.62 else ink)
save(7)
start(2.7)
for j,k in enumerate(codes):
 a=axs[0,j];q=pd.read_csv(e/'seeds.csv');q=q[(q.series=='Delhi_'+k)&(q.lead==24)]
 for z,c in enumerate([teal,gold,ink]):
    a.scatter(q['seed'+str(42+z)],np.arange(4)+.12*(z-1),color=c,label=str(42+z),marker=['o','s','^'][z])
 a.set(yticks=range(4),yticklabels=['CNN','LSTM','BiLSTM','CNN–LSTM'],ylim=(4,-.6),xlabel='Test RMSE (µg/m³)');a.legend(fontsize=8,ncol=3,loc='lower center');a.grid(axis='x',alpha=.2)
save(8)
