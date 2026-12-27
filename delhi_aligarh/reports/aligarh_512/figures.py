from check import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as md
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image
blue,teal,red,gold='#203F62','#008279','#B34724','#9F7610'
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.prop_cycle':plt.cycler(color=[blue,teal,red,gold,'#85538e','#636c75'])})
pdf=PdfPages(o/'Aligarh_512_figures.pdf');f=o/'figures';f.mkdir(exist_ok=True)
labels=['SO₂','NO₂','PM₁₀'];areas=['Residential','Commercial','Two-site mean']
def start(title,sub,n=3,k=3):
 global fig,axes
 fig,axes=plt.subplots(n,k,figsize=(12,8.5),squeeze=False)
 fig.subplots_adjust(top=.825,bottom=.10,left=.09,right=.97,hspace=.57,wspace=.27)
 fig.text(.065,.92,title,fontsize=19,color=blue,weight='bold');fig.text(.065,.868,sub,fontsize=10,color='#384958')
 for j,ax in enumerate(axes.flat):
  ax.set_title(areas[j//3]+'   /   '+labels[j%3] if n==3 else labels[j%3],fontsize=10,loc='left',color=blue,weight='bold')
  ax.set_axisbelow(True);ax.grid(axis='y',alpha=.15)
def finish(name,legend=False):
 if legend:
  ax=axes.flat[0];fig.legend(*ax.get_legend_handles_labels(),loc='lower center',ncol=6,frameon=False,bbox_to_anchor=(.5,.012))
 pdf.savefig(fig);fig.savefig(f/(name+'.png'),dpi=300);plt.close(fig)
def timeplot(ax,dt,values,gap,**opts):
 for a,b in zip([0]+gap,gap+[len(dt)]):
  ax.plot(dt[a:b],values[a:b],**opts)
  opts.pop('label',None)
cache=[read(tag) for tag in tags]
start('Aligarh   /   Observed 24-hour concentrations','Sampling dates in 2021–2023  •  µg/m³  •  Breaks indicate gaps longer than 14 days. The mean uses only dates shared by both sites.')
for ax,tag in zip(axes.flat,tags):
 d,y,*_=load(tag)
 timeplot(ax,d.date.values,y,np.where(d.gap_days>14)[0].tolist(),color=blue,marker='.',ms=2,lw=.9)
 ax.xaxis.set_major_locator(md.YearLocator());ax.xaxis.set_major_formatter(md.DateFormatter('%Y'))
finish('01_series')
start('Observed values and rolling forecasts','July–December 2023  •  µg/m³  •  Each prediction targets the next sampled day. Lines break across gaps longer than 14 days.')
for ax,(info,t,m) in zip(axes.flat,cache):
 for key,label,col in [('actual','Observed',blue),('Persistence','Persistence',gold),(info['single'],'Selected standalone',teal),(info['choice'],'Selected ensemble',red)]:
  timeplot(ax,t.index,t[key].values,np.where(t.gap_days>14)[0].tolist(),color=col,lw=1.2,marker='.',ms=3,label=label)
 ax.xaxis.set_major_formatter(md.DateFormatter('%b'));ax.xaxis.set_major_locator(md.MonthLocator())
finish('02_forecasts',True)
for j,(metric,methods) in enumerate([(v,g) for v in ['RMSE','MAE','R2'] for g in [bench+base,ens]],3):
 title='Standalone models and benchmarks' if len(methods)>9 else 'Bayesian ensembles'
 start(title+'   /   '+metric,'Matched dates within each panel  •  '+('Higher is better' if metric=='R2' else 'µg/m³, lower is better')+'  •  Teal marks the choice made before test scoring. Scales vary by panel.')
 fig.subplots_adjust(left=.105,wspace=.53,hspace=.36,bottom=.055)
 for ax,(info,t,m) in zip(axes.flat,cache):
  val=m.loc[methods,metric];bars=ax.barh(methods,val,color=[teal if n in [info['single'],info['choice']] else blue for n in methods])
  ax.invert_yaxis();ax.tick_params(labelsize=7);ax.bar_label(bars,fmt='%.2f',fontsize=7,padding=2)
  ax.set_xlim(min(0,min(val)*1.35),max(val)*1.27);ax.set_xticks([]);ax.grid(False)
 finish(f'{j:02d}_{metric}_'+('base' if len(methods)>9 else 'ensemble'))
start('Selected ensemble weights','Each row sums to one. Some calibration solutions assigned all weight to a single model. E9 members differ by series.',1,1)
ax=axes[0,0];ax.set_title('');ax.grid(False)
w=pd.DataFrame({tag:dict(zip(a['ensembles'][a['choice']]['members'],a['ensembles'][a['choice']]['weights'])) for tag,(a,t,m) in zip(tags,cache)}).T.fillna(0)
w.index=[tag+'  '+a['choice'] for tag,(a,t,m) in zip(tags,cache)]
w.plot.barh(stacked=True,colormap='tab10',ax=ax,legend=False);ax.invert_yaxis();ax.set_xlim(0,1);fig.subplots_adjust(left=.18,bottom=.17)
for block in ax.containers:ax.bar_label(block,labels=[f'{x:.1%}' if x>.10 else '' for x in block.datavalues],label_type='center',color='white',weight='bold')
finish('09_weights',True)
start('Bayesian search convergence','Best calibration RMSE to date (µg/m³) for the selected candidate  •  Five search seeds  •  10 initial and 30 adaptive evaluations')
for ax,tag,(a,t,m) in zip(axes.flat,tags,cache):
 s=pd.read_csv(o/tag/'search.csv')
 for _,r in s[s.ensemble==a['choice']].iterrows():ax.plot(range(1,41),r.values[2:].astype(float),label='Seed '+str(r.seed))
 ax.ticklabel_format(axis='y',useOffset=False);ax.yaxis.set_major_formatter('{x:.4f}')
finish('10_search',True)
start('Skill relative to persistence','Percentage reduction in test RMSE  •  Positive values favour the model. Line segments show 95% paired intervals for the ensemble gain in RMSE units below.',1,3)
fig.texts[-1].set_text('Percentage reduction in test RMSE  •  Positive values favour the model. Negative values favour carrying forward the last reading.')
for k,ax in enumerate(axes.flat):
 for j,(key,label,col) in enumerate([('single','Selected standalone',blue),('choice','Selected ensemble',teal)]):
  v=[100*(1-m.loc[a[key],'RMSE']/m.loc['Persistence','RMSE']) for a,t,m in cache[k::3]]
  bars=ax.bar(np.arange(3)+.35*(j-.5),v,.34,label=label,color=col);ax.bar_label(bars,fmt='%.1f',padding=2)
 ax.axhline(0,color='grey');ax.set_xticks(range(3),['R','C','Mean']);ax.margins(y=.16)
finish('11_skill',True)
start('Uncertainty in the difference from persistence','Selected ensemble minus persistence RMSE (µg/m³)  •  5,000 paired moving-block resamples  •  Negative values favour the ensemble.',1,3)
ci=pd.read_csv(o/'all_intervals.csv')
for k,ax in enumerate(axes.flat):
 for j,block in enumerate([3,5,7]):
  q=ci[(ci.comparator=='Persistence')&(ci.block==block)].set_index('series').loc[tags[k::3]]
  vals=[m.loc[a['choice'],'RMSE']-m.loc['Persistence','RMSE'] for a,t,m in cache[k::3]]
  y=np.arange(3)+.13*(j-1);col=[blue,red,teal][j]
  ax.hlines(y,q.lower,q.upper,color=col);ax.scatter(vals,y,c=col,label=f'{block} observations')
 ax.set_yticks(range(3),['R','C','Mean']);ax.invert_yaxis();ax.axvline(0,ls=':',c='gray')
finish('12_intervals',True)
start('Selected ensemble residuals','Forecast minus observation (µg/m³)  •  Positive values indicate overprediction.')
for ax,(a,t,m) in zip(axes.flat,cache):
 v=t[a['choice']]-t.actual;ax.scatter(t.index,v,c=np.where(v<0,red,teal),s=12);ax.axhline(0,c='grey');ax.xaxis.set_major_formatter(md.DateFormatter('%b'));ax.xaxis.set_major_locator(md.MonthLocator())
finish('13_residuals')
for k,net in enumerate(nets,14):
 start(net+'   /   Learning curves','RMSE (µg/m³) by epoch  •  Dashed lines show fitting error. Solid lines show selection error. Dots identify restored epochs.')
 for ax,tag in zip(axes.flat,tags):
  h=pd.read_csv(o/(tag+'_history.csv'))
  for seed,g in h[h.model==net].groupby('seed'):
   col=ax.plot(g.epoch,g.selection,label=str(seed))[0].get_color();ax.plot(g.epoch,g.fit,'--',color=col,alpha=.6);row=g.loc[g.selection.idxmin()];ax.scatter(row.epoch,row.selection,c=col,s=14)
 finish(str(k)+'_'+net,True)
pdf.close()
im=Image.new('RGB',(3*315,6*224),'white')
for j,path in enumerate(sorted(f.glob('*.png'))):
 pic=Image.open(path);pic.thumbnail((315,224));im.paste(pic,((j%3)*315,(j//3)*224))
im.save(o/'preview.jpg')
log('18 comparison and diagnostic figures saved as PDF and 300 dpi PNGs.')
