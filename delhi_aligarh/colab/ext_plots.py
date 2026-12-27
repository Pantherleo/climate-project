from ext_common import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.dates as md
from PIL import Image
s=pd.read_csv(folder/'summary.csv')
m=pd.read_csv(folder/'metrics.csv')
c=pd.read_csv(folder/'calibration.csv')
seeds=pd.read_csv(folder/'seeds.csv')
replay=pd.read_csv(folder/'replay.csv')
assert len(replay)==192
images=folder/'figures';images.mkdir(exist_ok=True)
pdf=PdfPages(folder/'Delhi_extended.pdf')
ink='#183650';teal='#007b71';gold='#b64318';purple='#7656ab'
mpl.rcParams.update({'font.size':10,'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.edgecolor':'#afc2cb','axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
names=['Southwest','North / central','East / south','Delhi']
def page(title,desc,rows=1,cal=False):
 global fig,axes
 fig,axes=plt.subplots(rows,2,figsize=(13,7.6),squeeze=False)
 fig.subplots_adjust(top=.76,left=.134,bottom=.15,right=.961,wspace=.38,hspace=.56)
 fig.text(.05,.93,'DELHI     /     FORECAST EVALUATION                             '+('CALIBRATION    •    2024' if cal else 'TEST    •    JAN 2025 – JUN 2026'),weight='bold',color=teal)
 fig.text(.05,.86,title,weight='bold',size=21)
 fig.text(.05,.81,desc,size=11)
 fig.text(.05,.04,'R1  Southwest (4)       R2  North / central (16)       R3  East / south (13)       Delhi  Station-count weights       •       All concentrations in µg/m³',fontsize=9)
 for j,t in enumerate(['PM₂.₅','PM₁₀']):axes[0,j].set_title(t,loc='left',weight='bold',fontsize=14,pad=11)
def save(name):
 pdf.savefig(fig);fig.savefig(images/(name+'.png'),dpi=300);plt.close(fig)
def sides(h):
 for j in range(2):yield axes[0,j],s[s.lead==h].set_index('series').loc[tags[j::2]]
page('Day-ahead forecasts improved on persistence','One prediction per day, issued at midnight IST for the next midnight. A shorter bar indicates lower RMSE.')
for ax,z in sides(24):
 for i,(k,co,label) in enumerate([('persistence','#91a7b4','Persistence'),('pooled',ink,'Pooled'),('robust',teal,'Worst-season objective')]):
    y=np.arange(4)+(i-1)*.22
    ax.barh(y,z[k],height=.185,color=co,label=label)
    for yy,x in zip(y,z[k]):ax.text(x+.65,yy,f'{x:.2f}',fontsize=9,va='center')
 ax.set(yticks=range(4),yticklabels=names,xlim=(0,z.persistence.max()*1.19),xlabel='RMSE (µg/m³)',ylim=(4.1,-.6))
 ax.legend(frameon=False,loc='lower left',fontsize=8,ncol=3,columnspacing=.7,handlelength=1)
save('01_day_ahead')
for h in [24,1]:
 page(str(h)+'h forecasts across seasons','Test RMSE for weights tuned to minimise the highest seasonal RMSE. Each pollutant has its own colour scale.')
 for ax,z in sides(h):
    A=m[(m.lead==h)&(m.model=='robust')].pivot(index='series',columns='season',values='RMSE').loc[z.index,['Winter','Pre-monsoon','Monsoon','Post-monsoon']].values
    ax.imshow(A,cmap='GnBu',aspect='auto')
    ax.set(yticks=range(4),yticklabels=names,xticks=range(4),xticklabels=['Winter','Pre-monsoon','Monsoon','Post-monsoon'])
    ax.tick_params(axis='x',labelsize=9)
    for (i,j),x in np.ndenumerate(A):ax.text(j,i,f'{x:.2f}',ha='center',va='center',weight='bold',color='white' if (x-A.min())/np.ptp(A)>.64 else ink)
 save(f'02_seasons_{h}')
 page(str(h)+'h sensitivity to the training seed','Test RMSE for seeds 42, 43 and 44. The diamond shows the RMSE of their averaged predictions. Each panel uses a local scale.',4)
 for i in range(4):
    for j in range(2):
        ax=axes[i,j];tag=tags[i*2+j]
        z=seeds[(seeds.series==tag)&(seeds.lead==h)]
        for k,col in enumerate(['seed42','seed43','seed44','average_prediction_RMSE']):
            ax.scatter(z[col],np.arange(4)+(.13*(k-1) if k<3 else 0),color=gold if k==3 else teal,s=31 if k==3 else 15,marker='D' if k==3 else 'o')
        ax.set(yticks=range(4),yticklabels=['CNN','LSTM','BiLSTM','CNN–LSTM'],ylim=(3.6,-.6));ax.tick_params(labelsize=8)
        ax.text(1,1.04,names[i],transform=ax.transAxes,ha='right',weight='bold',fontsize=9);ax.grid(axis='x',alpha=.2)
 save(f'03_seeds_{h}')
 page(str(h)+'h weights selected for seasonal robustness','Model contributions in percent. Neural predictions average three seeds. A weight of 100% selects a single model.',cal=True)
 for ax,z in sides(h):
    for i,(t,row) in enumerate(z.iterrows()):
        item=c[(c.lead==h)&(c.series==t)&(c['set']==row.robust_id)&(c.method=='robust')].iloc[0]
        left=0;ls=[]
        for name,v in zip(item.components.split(' + '),[item.w1,item.w2,item.w3]):
            ax.barh(i,v,left=left,color={'HW':ink,'XGB':gold}.get(name,teal),height=.46)
            left+=v;ls.append(f'{name} {v:.1%}')
        ax.text(0,i-.34,'    '.join(ls),fontsize=9)
    ax.set(yticks=range(4),yticklabels=names,ylim=(3.52,-.78),xlim=(0,1))
    ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1))
 save(f'04_weights_{h}')
page('Did the worst season improve?','Change in worst-season test RMSE versus pooled selection. Negative values favour seasonal optimisation. The two methods can select different models.',2)
for i,h in enumerate([24,1]):
 for j,(_,z) in enumerate(sides(h)):
    ax=axes[i,j];x=z.worst_robust-z.worst_pooled
    ax.barh(names,x,color=[teal if v<0 else gold for v in x]);ax.axvline(0,c=ink,lw=.8)
    ax.invert_yaxis();ax.set_xlabel(f'{h}h lead   /   Change in RMSE (µg/m³)');ax.margins(x=.22)
    for k,v in enumerate(x):ax.text(v,k,f'{v:+.3f}',va='center',ha='left' if v>=0 else 'right',fontsize=9)
save('05_worst_change')
page('Midnight observations and day-ahead forecasts','Delhi, first six weeks of January and July 2025. Blue shows observations and orange shows the seasonal ensemble. Missing days remain blank.',2)
for j,pm in enumerate(['PM25','PM10']):
 f=pd.read_csv(folder/f'pred_24_Delhi_{pm}.csv.gz',index_col=0,parse_dates=True)
 for i,month in enumerate([1,7]):
    a=f.reindex(pd.date_range(pd.Timestamp(2025,month,1),periods=42))
    ax=axes[i,j]
    for col,color in [('actual',ink),('robust',gold)]:ax.plot(a[col],color=color,marker='.',lw=1.4)
    ax.xaxis.set_major_locator(md.DayLocator(interval=8));ax.xaxis.set_major_formatter(md.DateFormatter('%d %b'));ax.set_ylabel('µg/m³')
save('06_midnight')
page('Day-ahead neural training histories','2022 tuning RMSE at each epoch for seed 42. The marked minima set the refit lengths for all three seeds.',4)
fig.texts[0].set_text('DELHI     /     MODEL DEVELOPMENT                         TUNING    •    2022')
for i in range(4):
 for j in range(2):
    ax=axes[i,j];tag=tags[i*2+j]
    for model,co in zip(families[2],[ink,teal,gold,purple]):
        hist=np.load(folder/f'h24_{tag}_{model}.npz')['history']
        ax.plot(np.arange(len(hist))+1,hist,color=co,lw=1.25,label=model.replace('_','–'))
        ax.scatter(np.argmin(hist)+1,min(hist),s=14,color=co)
    ax.tick_params(labelsize=8);ax.grid(alpha=.18)
    ax.text(1,1.04,names[i],transform=ax.transAxes,ha='right',fontsize=9,weight='bold')
    if i==3:ax.set_xlabel('Epoch')
axes[0,0].legend(ncol=2,frameon=False,fontsize=7,loc='upper right')
save('07_epochs')
page('Seasonal optimisation convergence','Median excess over the exact constrained solution for the selected sets across five searches. Display floor 0.000001 µg/m³.',2,True)
search=pd.read_csv(folder/'search.csv')
for i,h in enumerate([24,1]):
 for j,(_,z) in enumerate(sides(h)):
    ax=axes[i,j]
    for k,(tag,row) in enumerate(z.iterrows()):
        def match(a):return a[(a.lead==h)&(a.series==tag)&(a['set']==row.robust_id)&(a.method=='robust')]
        gap=match(search).iloc[:,5:].median().values-match(c).optimal.iloc[0]
        ax.semilogy(range(1,41),np.maximum(gap,1e-6),color=[teal,ink,gold,purple][k],label=names[k])
    ax.set_xlabel(f'{h}h lead   /   Objective evaluations');ax.grid(alpha=.18)
    ax.legend(ncol=2,frameon=False,fontsize=8)
save('08_search')
page('Repeatability of the original hourly shortlist','Each point is one seed for the neural model selected in January–June 2024. These runs use every eligible training hour.')
original=pd.read_csv(folder/'original_repeats.csv')
for j in range(2):
 ax=axes[0,j];labs=[]
 for i,tag in enumerate(tags[j::2]):
    group=original[original.series==tag]
    labs.append('R'+str(i+1)+'  '+group.model.iloc[0].replace('_','–') if i!=3 else 'Delhi  '+group.model.iloc[0].replace('_','–'))
    for k,color in enumerate([ink,teal,gold]):
        ax.scatter(group.RMSE.iloc[k],i+(k-1)*.09,color=color,s=45,label=str(42+k) if i==0 else None)
 ax.set(yticks=range(4),yticklabels=labs,ylim=(3.9,-.5),xlabel='Test RMSE (µg/m³)')
 ax.grid(axis='x',alpha=.2);ax.legend(frameon=False,ncol=3,loc='lower center')
save('09_original_seeds')
pdf.close()
sheet=Image.new('RGB',(900,1584),'white')
for i,f in enumerate(sorted(images.glob('*.png'))):sheet.paste(Image.open(f).resize((450,264)),(450*(i%2),264*(i//2)))
sheet.save(folder/'preview.jpg')
notify('Twelve figures generated: '+str((folder/'Delhi_extended.pdf').resolve()))
