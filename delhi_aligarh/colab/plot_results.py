"""Refresh the Delhi figure set from atomic checkpoints. No refitting."""
from pathlib import Path
import numpy as np,pandas as pd,matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.dates as md
from matplotlib.colors import LinearSegmentedColormap
import os,sys,time
os.chdir(Path(__file__).resolve().parents[1])
r=Path('reports/runs/delhi_local')
d=Path((r/'status.txt').read_text().splitlines()[0]);out=d/'figures';out.mkdir(exist_ok=True)
ink='#132e45';teal='#007969';gold='#c85422'
palette=[teal,gold,'#6554b3','#2369aa']
cmap=LinearSegmentedColormap.from_list('sea',['#eef6f4','#94d3c4','#167975','#0a3a4a'])
plt.rcParams.update({'font.size':10,'text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':'#bccdd1','axes.spines.top':False,'axes.spines.right':False,'xtick.color':ink,'ytick.color':ink,'pdf.fonttype':42})
labels=['R1','R2','R3','Delhi'];pm=['PM25','PM10'];titles=['PM₂.₅','PM₁₀']
models=['persistence','seasonal','ARIMA','HW','Prophet','RF','XGB','CNN','LSTM','BiLSTM','CNN_LSTM']
pretty=['Persistence','Seasonal naïve','ARIMA','Holt–Winters','Lagged Prophet','Random forest','XGBoost','1D-CNN','LSTM','BiLSTM','CNN–LSTM']
def render():
 data={};hist={};results=[]
 for g in labels:
  for k in pm:
   tag=g+'_'+k
   a=pd.read_csv(d/(tag+'.csv'),parse_dates=['time']).set_index('time')
   mask=a.phase.eq('selection').values
   df=a.loc[mask,['actual','persistence','seasonal']].copy()
   assert df.index.max()<pd.Timestamp('2024-07-01') and df.index.is_unique
   for m in models[2:]:
    path=d/(tag+'_'+m+'.npz')
    if not path.exists():continue
    with np.load(path) as z:
     assert np.array_equal(pd.Timestamp('2019-01-01')+pd.to_timedelta(z['positions'],unit='h'),a.index)
     df[m]=z['pred'][mask]
     if m in models[-4:]:hist[g,k,m]=z['history_or_params']
   for m in df.columns[1:]:
    e=df[m]-df.actual
    assert np.isfinite(e).all()
    results.append([g,k,m,len(e),np.sqrt((e**2).mean()),e.abs().mean(),e.mean(),1-(e**2).sum()/((df.actual-df.actual.mean())**2).sum()])
   data[g,k]=df
 metrics=pd.DataFrame(results,columns=['region','pollutant','model','hours','RMSE','MAE','bias','R2'])
 metrics.to_csv(out/'selection_metrics.csv',index=False)
 n=len(results)-16
 pdf=PdfPages(out/'temp.pdf')
 def page(title,sub,rows=1,cols=2):
    fig,ax=plt.subplots(rows,cols,figsize=(13,8),squeeze=False)
    fig.subplots_adjust(left=.115,right=.964,bottom=.156,top=.756,wspace=.32,hspace=.52)
    fig.text(.047,.939,'DELHI     /     ONE-HOUR FORECASTS                                   MODEL SELECTION     •     JAN–JUN 2024',color=teal,weight='bold')
    fig.text(.045,.873,title,fontsize=22,weight='bold')
    fig.text(.047,.829,sub,fontsize=11)
    fig.text(.047,.042,f'R1  Southwest (4)      R2  North / central (16)      R3  East / south (13)      Delhi  Fixed station-count weights                     {n}/72 fits available',fontsize=9)
    return fig,ax
 def save(fig,name):
    pdf.savefig(fig);fig.savefig(out/(name+'.png'),dpi=300);plt.close(fig)
 for metric in ['RMSE','MAE']:
    fig,axes=page(metric+' by region and model','Errors in µg/m³. Colour scale capped at the largest non-seasonal error. Outlines mark column minima.')
    for j,k in enumerate(pm):
        ax=axes[0,j]
        M=metrics[metrics.pollutant==k].pivot(index='model',columns='region',values=metric).reindex(index=models,columns=labels).values
        lo,hi=np.nanmin(M),np.nanmax(M[[i for i in range(len(M)) if i!=1]])
        ax.imshow(M,cmap=cmap,aspect='auto',vmin=lo,vmax=hi)
        ax.set(xticks=range(4),xticklabels=labels,yticks=range(len(models)),yticklabels=pretty)
        ax.set_title(titles[j],weight='bold')
        for (y,x),v in np.ndenumerate(M):
            best=v==np.nanmin(M[:,x])
            ax.text(x,y,f'{v:.2f}' if np.isfinite(v) else 'Pending',ha='center',va='center',weight='bold' if best else 'normal',color='white' if v>lo+.47*(hi-lo) else ink)
            if best:ax.add_patch(plt.Rectangle((x-.48,y-.46),.96,.92,fill=False,color=gold,lw=2))
    save(fig,metric)
 fig,axes=page('Delhi observations and forecasts','First seven days of January, March and June. Gaps indicate excluded evaluation hours. The leading fitted model is selected over January–June.',3,2)
 for j,k in enumerate(pm):
    a=data['Delhi',k]
    m=min(a.columns[3:],key=lambda m:((a[m]-a.actual)**2).mean())
    for h,month in enumerate([1,3,6]):
        ax=axes[h,j];idx=pd.date_range(pd.Timestamp(2024,month,1),periods=168,freq='h')
        t=a.reindex(idx)
        for key,color,lw in [('actual',ink,1.8),(m,gold,1.2)]:ax.plot(idx,t[key],color=color,lw=lw,label='Observed' if key=='actual' else pretty[models.index(key)])
        ax.xaxis.set_major_formatter(md.DateFormatter('%d %b'));ax.xaxis.set_major_locator(md.DayLocator());ax.set_ylabel('µg/m³')
        ax.set_title(titles[j],loc='left',weight='bold');ax.grid(axis='y',alpha=.2)
        if h==0:ax.legend(ncol=2,frameon=False,loc='lower right',bbox_to_anchor=(1,1))
 save(fig,'forecasts')
 for j,k in enumerate(pm):
    fig,axes=page(titles[j]+' neural network convergence','Validation RMSE by epoch. Dots mark the minimum for each network. Early stopping patience was five epochs, with a maximum of 50.',2,2)
    for ax,g in zip(axes.flat,labels):
        for m,color in zip(models[-4:],palette):
            if (g,k,m) not in hist:continue
            v=hist[g,k,m];ax.plot(np.arange(1,len(v)+1),v,color=color,label=pretty[models.index(m)],lw=1.7)
            ax.scatter(np.argmin(v)+1,min(v),s=24,c=color)
        ax.set_title(g,loc='left',weight='bold');ax.set_ylabel('RMSE (µg/m³)');ax.set_xlabel('Epoch');ax.grid(alpha=.18)
    axes[0,0].legend(ncol=2,frameon=False,fontsize=8)
    save(fig,k+'_convergence')
 fig,axes=page('Delhi forecast errors by hour','Mean forecast minus observed concentration in µg/m³. Positive values indicate overprediction. All evaluated hours use Indian Standard Time.')
 for j,k in enumerate(pm):
    ax=axes[0,j];a=data['Delhi',k]
    for m,c in zip(['persistence','XGB','RF','BiLSTM'],[ink,*palette]):
        if m in a:ax.plot((a[m]-a.actual).groupby(a.index.hour).mean(),label=pretty[models.index(m)],color=c,marker='.',lw=1.8)
    ax.axhline(0,color=ink,lw=.7);ax.set(xticks=[0,4,8,12,16,20,23],xlabel='Hour (IST)',ylabel='Mean error (µg/m³)');ax.set_title(titles[j],weight='bold');ax.legend(frameon=False);ax.grid(alpha=.18)
 save(fig,'hourly_bias')
 fig,axes=page('Delhi accuracy relative to persistence','Percentage reduction in RMSE. A negative value means the model performed worse than using the last observation.')
 for j,k in enumerate(pm):
    ax=axes[0,j];a=metrics[(metrics.region=='Delhi')&(metrics.pollutant==k)].set_index('model').RMSE
    vals=(100*(1-a.reindex(models[2:])/a.persistence)).values
    ax.barh(range(9),vals,color=[teal if v>=0 else gold for v in vals],height=.62)
    ax.set(yticks=range(9),yticklabels=pretty[2:],xlim=(-6,39),xlabel='RMSE reduction (%)')
    ax.invert_yaxis();ax.axvline(0,color=ink,lw=.8);ax.set_title(titles[j],weight='bold')
    for i,v in enumerate(vals):
        if np.isfinite(v):ax.text(max(v,0)+.65,i,f'{v:.1f}%',va='center',weight='bold')
 save(fig,'skill')
 fig,axes=page('Delhi forecast agreement','Each point represents one matched hour. The dashed diagonal represents exact agreement. Models selected by validation RMSE.')
 for j,k in enumerate(pm):
    ax=axes[0,j];a=data['Delhi',k]
    m=min(a.columns[3:],key=lambda m:((a[m]-a.actual)**2).mean())
    lim=max(a.actual.max(),a[m].max())*1.04
    ax.scatter(a.actual,a[m],s=8,c=teal,alpha=.28,edgecolors='none')
    ax.plot([0,lim],[0,lim],ls='--',lw=1.3,color=gold)
    ax.set(xlim=(0,lim),ylim=(0,lim),xlabel='Observed (µg/m³)',ylabel='Predicted (µg/m³)',aspect='equal')
    ax.set_title(titles[j]+'   /   '+pretty[models.index(m)],weight='bold')
    ax.text(.04,.93,f'{len(a):,} hours',transform=ax.transAxes)
 save(fig,'agreement')
 pdf.close();(out/'temp.pdf').replace(out/'Delhi_validation.pdf')
 print(n,'fits plotted',flush=True)
 return n
if __name__=='__main__':
 n=render()
 while '--watch' in sys.argv and n<72:
    time.sleep(30)
    if len(list(d.glob('*.npz')))!=n:n=render()
    if 'exit codes' in (r/'status.txt').read_text() and not list(d.glob('*.error')):break
