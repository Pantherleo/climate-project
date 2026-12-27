from study import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import PercentFormatter
import matplotlib.dates as md
lock=frozen()
s=pd.read_csv(out/'test_summary.csv').set_index('series')
m=pd.read_csv(out/'test_metrics.csv')
c=pd.read_csv(out/'calibration.csv')
conv=pd.read_csv(out/'convergence.csv')
figs=out/'figures';figs.mkdir(exist_ok=True)
pdf=PdfPages(out/'Delhi_ensemble_results.pdf')
ink='#16344b';teal='#00796c';red='#b44521';gray='#75869c'
colors=[ink,red,teal,'#73438d']
plt.rcParams.update({'font.size':10,'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.edgecolor':'#bacbd1','axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
names=['R1  Southwest','R2  North / central','R3  East / south','Delhi']
def page(title,desc,period='INDEPENDENT TEST    /    JAN 2025 – JUN 2026',rows=1):
 global fig,axes
 fig,axes=plt.subplots(rows,2,figsize=(13,7.6),squeeze=False)
 fig.subplots_adjust(top=.76,left=.145,bottom=.16,right=.967,wspace=.43,hspace=.55)
 fig.text(.046,.932,'DELHI     /     ONE-HOUR FORECASTS                                       '+period,weight='bold',color=teal)
 fig.text(.045,.865,title,weight='bold',size=21)
 fig.text(.046,.81,desc,size=11)
 fig.text(.046,.042,'R1    4 monitors          R2    16 monitors          R3    13 monitors          Delhi    Fixed station-count weights          •          Concentrations in µg/m³',size=10)
 for j,t in enumerate(['PM₂.₅','PM₁₀']):axes[0,j].set_title(t,loc='left',weight='bold',fontsize=14,pad=11)
def save(name):
 pdf.savefig(fig);fig.savefig(figs/(name+'.png'),dpi=300);plt.close(fig)
def sides():
 for j in range(2):yield axes[0,j],s.loc[tags[j::2]]
page('The selected ensembles reduced error in all eight comparisons','Percentage reduction in RMSE versus the standalone model chosen in January–June 2024. Positive values favour the ensemble.')
for ax,z in sides():
 v=z.improvement_vs_single_pct
 ax.barh(names,v,color=[teal]*3+[ink],height=.55)
 ax.set_xlim(0,5);ax.invert_yaxis();ax.xaxis.set_major_locator(md.DayLocator(interval=2));ax.xaxis.set_major_formatter(PercentFormatter(100,0))
 for i,x in enumerate(v):ax.text(x+.08,i,f'{x:.2f}%',va='center',weight='bold')
save('01_gain')
page('Uncertainty in the change in forecast error','Ensemble minus standalone RMSE. Bars show individual 95% paired block bootstrap intervals using 2,000 seven-day resamples.')
for ax,z in sides():
 x=z.bayes-z.single_RMSE
 ax.axvline(0,color=red,ls='--');ax.errorbar(x,names,xerr=[x-z.delta_low,z.delta_high-x],fmt='o',color=teal,capsize=5);ax.invert_yaxis();ax.margins(y=.2);ax.set_xlabel('RMSE difference (µg/m³)')
save('02_intervals')
page('How the selected forecasts were combined','Labels show model names and percentage weights. HW denotes Holt–Winters. Prophet includes one-hour and 24-hour lags.','CALIBRATION    /    JUL–DEC 2024')
for ax,z in sides():
 for i,(tag,row) in enumerate(z.iterrows()):
    item=lock[tag]['ensembles'][row.ensemble]
    left=0
    for name,w in zip(item['models'],item['weights']['bayes']):
        name=name.replace('_','–')
        co=colors[next(k for k,v in enumerate(families) if name.replace('–','_') in v)]
        ax.barh(i,w,left=left,color=co,height=.46)
        left+=w
    ax.text(0,i-.33,'    '.join(f'{q.replace("_","–")} {v:.1%}' for q,v in zip(item['models'],item['weights']['bayes'])),fontsize=9)
 ax.set(yticks=range(4),yticklabels=names,xlim=(0,1),ylim=(3.55,-.75));ax.xaxis.set_major_locator(md.DayLocator(interval=2));ax.xaxis.set_major_formatter(PercentFormatter(1))
save('03_weights')
page('Bayesian search versus the constrained optimum','Median best RMSE gap across five seeds for each selected ensemble. The first ten trials initialise the search. Display floor is 0.000001.','CALIBRATION    /    JUL–DEC 2024')
for ax,z in sides():
 for i,(tag,row) in enumerate(z.iterrows()):
    val=conv[(conv.series==tag)&(conv.ensemble==row.ensemble)].iloc[:,3:].median().values
    exact=c[(c.series==tag)&(c.ensemble==row.ensemble)&(c.method=='exact')].RMSE.iloc[0]
    ax.semilogy(range(1,41),np.maximum(val-exact,1e-6),color=colors[i],label=names[i],lw=2)
 ax.set(xlabel='Objective evaluations',ylabel='Excess RMSE (µg/m³)');ax.legend(frameon=False,fontsize=9);ax.grid(alpha=.15)
save('04_convergence')
page('Which weighting method transferred to the test period?','Each column uses the same selected components. Outlines mark the lowest test RMSE. The test scores did not determine the weights.')
for ax,z in sides():
 mat=[]
 for tag,row in z.iterrows():
    v=m[m.series==tag].set_index('forecast').RMSE
    mat.append([v[row.ensemble+'_'+method] for method in ['equal','inverse','grid','exact','bayes']])
 A=np.array(mat).T
 ax.imshow((A/A.min(0)-1)*100,cmap='Blues',aspect='auto',vmin=0,vmax=max(1,(A/A.min(0)-1).max()*180))
 ax.set(xticks=range(4),xticklabels=['R1','R2','R3','Delhi'],yticks=range(5),yticklabels=['Equal','Inverse RMSE','Grid','Exact','Bayesian'])
 for (i,j),v in np.ndenumerate(A):
    ax.text(j,i,f'{v:.4f}',ha='center',va='center',fontsize=10)
    if v==A[:,j].min():ax.add_patch(plt.Rectangle((j-.48,i-.48),.96,.96,fill=False,color=red,lw=2))
save('05_weighting')
page('Delhi observations and one-hour forecasts','First week of January, July and November 2025. Dark blue shows observed concentrations. Orange shows the selected Bayesian ensemble.',rows=3)
for j,pm in enumerate(['PM25','PM10']):
 a=pd.read_csv(out/(pm+'_matched.csv.gz'),index_col='time',parse_dates=True)
 for i,month in enumerate([1,7,11]):
    ax=axes[i,j];t=a.reindex(pd.date_range(pd.Timestamp(2025,month,1),periods=168,freq='h'))
    ax.plot(t.actual,color=ink,lw=1.8);ax.plot(t.selected,color=red,lw=1.1);ax.xaxis.set_major_locator(md.DayLocator(interval=2));ax.xaxis.set_major_formatter(md.DateFormatter('%d %b'));ax.set_ylabel('µg/m³')
save('06_forecasts')
page('Direct and regionally combined forecasts were close','Same 11,136 Delhi hours per pollutant. Regional forecasts use fixed weights of 4/33, 16/33 and 13/33. Lower RMSE is better.')
for ax,(_,row) in zip(axes[0],pd.read_csv(out/'spatial.csv').iterrows()):
 vals=[row.direct,row.bottom_up]
 ax.bar(['Direct Delhi','Regional blend'],vals,color=[ink,teal],width=.57);ax.set_ylabel('RMSE (µg/m³)');ax.set_ylim(0,max(vals)*1.24)
 for i,x in enumerate(vals):ax.text(i,x*1.025,f'{x:.3f}',ha='center',weight='bold')
save('07_spatial')
pdf.close()
from PIL import Image
sheet=Image.new('RGB',(1040,1216),'white')
for i,f in enumerate(sorted(figs.glob('*.png'))):
 sheet.paste(Image.open(f).resize((520,304)),(520*(i%2),304*(i//2)))
sheet.save(out/'preview.jpg')
live('Seven independent study figures rendered. '+str(out.resolve()))
