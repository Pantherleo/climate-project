from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt,matplotlib.dates as md
from matplotlib.patches import FancyBboxPatch
import numpy as np,pandas as pd
w=Path('manuscript/work')
p=Path('reports/aligarh_512');v=p.parent/'aligarh_cv'
navy,teal,red,gold='#163B59','#00776F','#B34422','#94680B'
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':navy,'text.color':navy,'axes.titlecolor':navy})
def save(key):
 plt.savefig(w/('al_'+key+'.png'),dpi=300);plt.close()
fig,ax=plt.subplots(figsize=(8,6.88));fig.subplots_adjust(0,0,1,1);ax.axis('off');ax.set(xlim=(0,10),ylim=(0,10))
for j,(title,lines) in enumerate([('Delhi  •  Hourly monitoring',['33 monitors in three regions\nPM₂.₅ and PM₁₀, 2019–June 2026','Regional means and station-count\nweighted Delhi series','One hour ahead and following midnight\nHourly concentration at each target','Nine individual models, eight ensembles\nChronological selection and calibration','Test from January 2025 to June 2026\nCheck station peaks and forecast bounds']),('Aligarh  •  Intermittent sampling',['Two series, 512 station-days\nSO₂, NO₂ and PM₁₀, 2021–2023','Recalculate 24-hour means\nPair 253 dates for the two-site mean','Next sampled 24-hour concentration\nVariable interval between samples','Ten individual models, nine ensembles\nSeparate selection and calibration','Test from July to December 2023\nExpanding windows and interval checks'])]):
 x=2.52+j*4.96;color=[navy,teal][j]
 ax.text(x,9.57,title,weight='bold',ha='center',color=color,fontsize=12)
 for k,t in enumerate(lines):
  y=8.6-1.53*k
  ax.add_patch(FancyBboxPatch((x-2.29,y-.53),4.58,1.06,boxstyle='round,pad=.025,rounding_size=.1',fc=['#E7F0F8','#E2F4EF'][j],ec=color,lw=.85))
  ax.text(x,y,t,ha='center',va='center',fontsize=10.2)
  ax.annotate('',(x,y-.92 if k<4 else 1.32),(x,y-.56),arrowprops=dict(arrowstyle='->',color=color))
ax.add_patch(FancyBboxPatch((.24,.16),9.52,1.08,boxstyle='round,pad=.02',fc=navy,ec=navy))
ax.text(5,.7,'Compare errors within each task and skill relative to persistence across tasks\nInterpret model rankings in relation to the target, sampling interval and test coverage',ha='center',va='center',color='white',fontsize=10.1)
save('workflow')
labs=['SO₂','NO₂','PM₁₀'];pm=['SO2','NO2','PM10'];areas=['R','C','Mean'];tags=[r+'_'+t for r in areas for t in pm]
c=pd.read_csv(v/'comparison.csv').set_index('series').loc[tags]
m=pd.read_csv(v/'metrics.csv');m=m[m.stage=='all_test'].pivot(index='series',columns='model',values='RMSE')
primary=pd.read_csv(p/'summary.csv').set_index('series')
fig,axes=plt.subplots(3,1,figsize=(8.6,4.7),sharex=True,layout='constrained')
for j,ax in enumerate(axes):
 d=pd.read_csv(v/('Mean_'+pm[j])/'predictions.csv',parse_dates=['date'])
 for k,title,col in [('actual','Observed',navy),('Persistence','Persistence',gold),('original','Original ensemble',red),('pooled','Pooled CV',teal)]:
  for i,(_,g) in enumerate(d.groupby((d.date.diff().dt.days>14).cumsum())):
   ax.plot(g.date,g[k],'.-',c=col,lw=1.15,ms=3,label=title if i==0 else None)
 ax.set_ylabel(labs[j]);ax.xaxis.set_major_locator(md.MonthLocator());ax.xaxis.set_major_formatter(md.DateFormatter('%b'));ax.grid(alpha=.15)
axes[0].legend(ncol=4,loc='lower center',bbox_to_anchor=(.5,1),frameon=False)
save('traces')
fig,axes=plt.subplots(1,3,figsize=(8.6,3.3),layout='constrained')
for j,ax in enumerate(axes):
 for k,(col,key,lab) in enumerate([(navy,'original','Original'),(teal,'pooled','Pooled CV'),(red,'worst','Worst season')]):
  g=c.iloc[j::3];y=100*(1-g[key]/g.persistence)
  ax.bar(np.arange(3)+(k-1)*.245,y,.23,color=col,label=lab)
 ax.set_xticks(range(3),['R','C','Mean']);ax.set_title(labs[j]);ax.axhline(0,c='gray',lw=.7);ax.grid(axis='y',alpha=.2)
axes[0].set_ylabel('RMSE reduction (%)');fig.legend(*axes[0].get_legend_handles_labels(),ncol=3,loc='outside lower center',frameon=False)
save('season')
g=pd.read_csv('reports/aligarh_match/comparison.csv')
fig,axes=plt.subplots(1,3,figsize=(8.6,3.4),layout='constrained')
for j,ax in enumerate(axes):
 for k,(grp,lab,col) in enumerate([('3d','3 days (16)',teal),('4d','4 days (18)',red),('5to7d','5–7 days (7)',navy)]):
  t=g[g['sample']==grp].set_index('series').loc[tags[j::3]]
  ax.bar(np.arange(3)+(k-1)*.25,100*(1-t.pooled/t.Persistence),.23,color=col,label=lab)
 ax.set_xticks(range(3),['R','C','Mean']);ax.set_title(labs[j]);ax.axhline(0,c='gray',lw=.7);ax.grid(axis='y',alpha=.2)
axes[0].set_ylabel('RMSE reduction (%)');fig.legend(*axes[0].get_legend_handles_labels(),ncol=3,loc='outside lower center',frameon=False)
save('gaps')
z=pd.read_csv('reports/delhi_sensitivity/all_metrics.csv');z=z[(z.variant=='original')&(z.series=='Delhi_PM10')]
methods=['ARIMA','HW','Prophet','RF','XGB','CNN','LSTM','BiLSTM','CNN_LSTM']
comp={}
for h in [1,24]:
 b=z[z.lead==h].set_index('model')
 comp[str(h)]=b.loc[methods+[('E8' if h==1 else 'E1')],'RMSE'].values
 comp['p'+str(h)]=b.loc['persistence','RMSE']
comp['ali']=m.loc['Mean_PM10',methods+['pooled']].values
comp['pali']=c.loc['Mean_PM10','persistence']
fig,ax=plt.subplots(figsize=(8.5,4.25),layout='constrained')
for j,(key,col,title) in enumerate([('1',navy,'Delhi, 1 h'),('24',gold,'Delhi, following midnight'),('ali',teal,'Aligarh, next sample')]):
 ax.scatter(100*(1-comp[key]/comp['p'+key]),np.arange(10)+(j-1)*.21,marker=['o','s','^'][j],s=32,c=col,label=title)
ax.axvline(0,c=red,lw=1,ls='--');ax.set_yticks(range(10),['ARIMA','Holt–Winters','Prophet','Random Forest','XGBoost','CNN','LSTM','BiLSTM','CNN–LSTM','Ensemble']);ax.invert_yaxis();ax.grid(axis='y',alpha=.23)
ax.set_xlabel('PM₁₀ RMSE reduction relative to persistence (%)');ax.legend(loc='lower center',bbox_to_anchor=(.5,1),ncol=3,frameon=False)
save('compare')
for key in ['1','24','ali']:print(key,comp[key].round(3),np.round(100*(1-comp[key]/comp['p'+key]),2))
d=pd.read_csv('reports/delhi_sensitivity/selected_forecasts.csv.gz')
for y in [d[(d.series=='Delhi_PM10')&(d.lead==1)].observed,d[(d.series=='Delhi_PM10')&(d.lead==24)].observed,pd.read_csv(v/'Mean_PM10/predictions.csv').actual]:print(len(y),y.mean(),y.std(ddof=0))
print(pd.read_csv(p/'C.csv').SO2.describe())
