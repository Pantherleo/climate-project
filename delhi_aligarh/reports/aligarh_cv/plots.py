from calibrate import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as md
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image
blue,teal,rust,gold,purple='#25486a','#007968','#c54b24','#bc7c08','#785299'
colors=[blue,teal,rust,gold,purple]
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.prop_cycle':plt.cycler(color=colors)})
folder=o/'figures';folder.mkdir(exist_ok=True);pdf=PdfPages(o/'Aligarh_CV_figures.pdf')
s=pd.read_csv(o/'comparison.csv',index_col='series')
m=pd.read_csv(o/'metrics.csv')
p=pd.read_csv(o/'paired.csv')
label=['SO₂','NO₂','PM₁₀'];regions=['Residential','Commercial','Two-site mean']
def begin(title,description,n=1,k=3):
 global fig,ax
 fig,ax=plt.subplots(n,k,figsize=(12,7.5),squeeze=False)
 fig.subplots_adjust(left=.08,right=.97,top=.82,bottom=.16,hspace=.54,wspace=.30)
 fig.text(.065,.925,title,fontsize=18,color=blue,weight='bold');fig.text(.065,.87,description,fontsize=10,color='#344562')
 for j,a in enumerate(ax.flat):
  a.set_axisbelow(True);a.grid(axis='y',alpha=.16)
  if k==3:a.set_title((regions[j//3]+'   /   ' if n==3 else '')+label[j%3],loc='left',weight='bold')
def end(name,legend=True):
 if legend:fig.legend(*ax.flat[0].get_legend_handles_labels(),loc='lower center',ncol=5,frameon=False,bbox_to_anchor=(.5,.025))
 pdf.savefig(fig);fig.savefig(folder/(name+'.png'),dpi=300);plt.close(fig)
begin('Expanding windows and seasonal coverage','Each fit uses all preceding sample dates. Seasonal calibration uses the four orange validation windows only.',2,1)
a,b=ax.flat
for j,(k,f,d,y,X,n) in enumerate(folds(tags[0])):
 a.barh(j,n,color=blue,label='Fit' if j==0 else None)
 a.barh(j,len(y)-n,left=n,color=rust if k<5 else teal,label='Validation' if j==0 else 'Test (R and mean)' if j==4 else None)
 a.text(n/2,j,str(n),color='white',ha='center',va='center')
 a.text((n+len(y))/2,j,str(len(y)-n),color='white',ha='center',va='center')
a.set_yticks(range(5),['Jul–Sep 22','Oct–Dec 22','Jan–Mar 23','Apr–Jun 23','Jul–Dec 23']);a.invert_yaxis();a.set_xlabel('Number of observations');a.legend(ncol=3,loc='lower right',bbox_to_anchor=(1,1))
for j,(lab,k,fn) in enumerate([('Validation',0,'validation'),('Test R / mean',0,'predictions'),('Test commercial',3,'predictions')]):
 v=pd.read_csv(o/tags[k]/(fn+'.csv')).season.value_counts().reindex(seasons,fill_value=0)
 b.bar_label(b.bar(np.arange(4)+.24*(j-1),v,.23,color=colors[j],label=lab),padding=3)
b.set_xticks(range(4),seasons);b.set_ylim(0,44);b.legend(ncol=3,loc='upper right');b.set_ylabel('Sample dates')
end('01_design',False)
names=['persistence','original','pooled','balanced','worst'];titles=['Persistence','Original ensemble','Pooled CV','Equal seasons','Worst season']
for u,field in enumerate(['RMSE','MAE','R2'],2):
 begin('Test performance   /   '+('R²' if field=='R2' else field),'July–December 2023  •  R = residential, C = commercial. Each series uses its original test dates. '+('Higher is better.' if field=='R2' else 'Errors in µg/m³. Lower is better.'))
 for j,a in enumerate(ax.flat):
  for k,(key,title) in enumerate(zip(names,titles)):
   g=m[(m.stage=='all_test')&(m.model==('Persistence' if key=='persistence' else key))].set_index('series').loc[tags[j::3]]
   bars=a.bar(np.arange(3)+(k-2)*.16,g[field],.15,label=title)
   a.bar_label(bars,fmt='%.2f',rotation=90,padding=3,fontsize=8)
  a.set_xticks(range(3),['R','C','Mean']);a.set_ylim(top=a.get_ylim()[1]*1.13)
 end(f'0{u}_'+field)
begin('Changes from the original ensemble','Paired RMSE difference (µg/m³) with 95% moving-block intervals  •  5,000 resamples of five observations  •  Negative favours the updated method.')
for j,a in enumerate(ax.flat):
 for k,key in enumerate(modes):
  g=p[(p.block==5)&(p.reference=='original')&(p.method==key)].set_index('series').loc[tags[j::3]]
  y=np.arange(3)+(k-1)*.16
  a.hlines(y,g.low,g.high,color=colors[k+2]);a.scatter(g.delta,y,color=colors[k+2],label=titles[k+2])
 a.axvline(0,ls=':',color=blue);a.set_yticks(range(3),['R','C','Mean']);a.invert_yaxis()
end('05_paired')
begin('Rolling test forecasts   /   Equal-season calibration','Concentrations in µg/m³  •  Each forecast targets the next sampled day. Lines are broken across gaps exceeding 14 days.',3)
for tag,a in zip(tags,ax.flat):
 t=pd.read_csv(o/tag/'predictions.csv',parse_dates=['date'])
 for key,title,col in [('actual','Observed',blue),('original','Original',rust),('balanced','Equal seasons',teal)]:
  for h,g in t.groupby((t.date.diff().dt.days>14).cumsum()):
   a.plot(g.date,g[key],'.-',ms=3,lw=1.2,color=col,label=title if h==0 else None)
 a.xaxis.set_major_locator(md.MonthLocator());a.xaxis.set_major_formatter(md.DateFormatter('%b'))
end('06_traces')
begin('Validation RMSE by season','Calibration diagnostics for fitted weights (µg/m³)  •  DJF, MAM, JJAS and ON refer to calendar months. These are development scores.',3)
for tag,a in zip(tags,ax.flat):
 for k,key in enumerate(modes):
  g=m[(m.series==tag)&(m.stage=='validation')&(m.model==key)].set_index('group').loc[seasons]
  a.bar(np.arange(4)+.24*(k-1),g.RMSE,.23,color=colors[k+2],label=titles[k+2])
 a.set_xticks(range(4),['DJF','MAM','JJAS','ON'])
end('07_seasons')
begin('Selected Bayesian weights','Each bar sums to one. A single colour means the optimiser assigned full weight to one member.',3)
L=json.loads((o/'locked.json').read_text())
for tag,a in zip(tags,ax.flat):
 left=np.zeros(3)
 for j,model in enumerate(models):
  v=[]
  for mode in modes:
   r=L[tag]['sets'][L[tag][mode]];v.append(dict(zip(r['members'],r[mode]['w'])).get(model,0))
  a.barh(range(3),v,left=left,color=plt.cm.tab10(j),label=model);left+=np.array(v)
 a.set_yticks(range(3),['Pooled','Balanced','Worst']);a.set_xlim(0,1);a.invert_yaxis()
fig.subplots_adjust(wspace=.42)
end('08_weights')
begin('Standalone models   /   Change in test RMSE','Refitted minus original, in µg/m³. Lower values favour refitting. Neural fits use a fixed 25 epochs in the updated protocol.',3)
for tag,a in zip(tags,ax.flat):
 def get(stage):return m[(m.series==tag)&(m.stage==stage)].set_index('model').loc[models].RMSE.values
 v=get('all_test')-get('old_test');a.barh(models,v,color=np.where(v<0,teal,rust));a.axvline(0,color=blue,lw=.7);a.tick_params(labelsize=7)
fig.subplots_adjust(left=.12,wspace=.54,bottom=.08)
end('09_standalone',False)
pdf.close()
preview=Image.new('RGB',(1050,666),'white')
for j,f in enumerate(sorted(folder.glob('*.png'))):
 im=Image.open(f);im.thumbnail((350,222));preview.paste(im,((j%3)*350,(j//3)*222))
preview.save(o/'preview.jpg')
log('Nine comparison figures saved in PDF and PNG formats.')

