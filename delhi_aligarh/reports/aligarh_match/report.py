from analyse import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image
from textwrap import fill
D=pd.read_csv(O/'comparison.csv')
C=pd.read_csv(O/'intervals.csv')
A=pd.read_csv(O/'metrics.csv')
tags=[r+'_'+p for r in ['R','C','Mean'] for p in ['SO2','NO2','PM10']]
pol=['SO₂','NO₂','PM₁₀'];areas=['Residential','Commercial','Two-site mean']
series=[a+' '+p for a in areas for p in pol]
def select(k):return D[D['sample']==k].set_index('series').loc[tags]
def fmt(v):return '—' if pd.isna(v) else f'{v:.3f}'.replace('-','−')
def vals(q,cols):return [[name]+[fmt(x) for x in row] for name,row in zip(series,q[cols].values)]
navy,blue,teal,rust,ink,light='#132D47','#335E91','#007B73','#B04426','#20394D','#EAF2F5'
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'text.color':ink,'axes.titlecolor':navy})
pdf=PdfPages(O/'Aligarh_interval_review.pdf')
def start(title,subtitle):
 global fig
 fig=plt.figure(figsize=(11.7,8.3))
 fig.text(.055,.934,'ALIGARH    /    AIR QUALITY FORECASTING                                      JUL–DEC 2023     •     RETROSPECTIVE SENSITIVITY ANALYSIS',color=teal,fontsize=10,weight='bold')
 fig.text(.055,.86,title,color=navy,weight='bold',fontsize=21)
 fig.text(.055,.805,subtitle,fontsize=11)
def end(name,foot):
 fig.text(.055,.103,fill(foot,142),va='top',fontsize=10,linespacing=1.4)
 fig.text(.055,.029,'ALIGARH     /     MATCHED SAMPLING INTERVALS',fontsize=8,color=teal)
 fig.text(.94,.029,name[:2],ha='right',fontsize=9,color=teal)
 pdf.savefig(fig);fig.savefig(O/(name+'.png'),dpi=240);plt.close(fig)
def table(headers,rows,box,widths):
 ax=fig.add_axes(box);ax.axis('off')
 tb=ax.table(cellText=rows,colLabels=headers,cellLoc='center',colWidths=widths,bbox=[0,0,1,1]);tb.auto_set_font_size(False);tb.set_fontsize(10)
 for (i,j),cell in tb.get_celld().items():
  cell.set_facecolor(navy if not i else light if i%2 else 'white');cell.set_edgecolor('white')
  if not i:cell.set_text_props(color='white',weight='bold')
  if not j:cell.set_text_props(ha='left',weight='bold')
q=select('origin')
start('What changes when forecast dates align?','Pooled CV beat the original ensemble in seven of nine series on 41 matched origins. It beat persistence in four.')
table(['Series','Persistence','Original','Refit only','Pooled CV','Balanced','Worst season'],vals(q,['Persistence','original','old_weights_refit','pooled','balanced','worst']),[.055,.295,.89,.455],[.22,.13,.11,.12,.13,.13,.16])
fig.text(.055,.246,'Table 1    /    RMSE in µg/m³. Lower values indicate smaller errors.',weight='bold')
fig.text(.055,.193,fill('Original uses the previous ensemble. Refit only applies its weights to updated predictions. Pooled CV uses all 107 validation forecasts. Balanced gives each season equal weight. Worst season minimises the largest seasonal RMSE.',140),linespacing=1.35)
end('01_comparison','These analyses reuse the earlier test period. No models were retrained and no weights were selected from test results. The original full-sample scores remain the benchmark.')
start('How matching changes the comparison','Entries give pooled CV RMSE minus persistence RMSE (µg/m³). Negative values favour pooled CV.')
samples=['native','shared','origin','history14','3d','4d','5to7d']
rows=[[label]+[fmt((select(k).pooled-select(k).Persistence).iloc[j]) for k in samples] for j,label in enumerate(series)]
table(['Series','Full','Shared','Origin','14 dates','3 days','4 days','5–7 days'],rows,[.055,.30,.89,.455],[.23]+[.11]*7)
fig.text(.055,.248,'Table 2    /    Full = 42 dates for residential and mean, 48 for commercial. Shared = 42 common targets.',weight='bold')
fig.text(.055,.193,fill('Origin requires the same target and preceding sample (41 dates). The stricter match requires all 14 preceding sample dates to agree (28 dates). The last three columns split the 41 origins into 16, 18 and 7 observations.',139),linespacing=1.35)
end('02_matching','Only 27 July had different preceding dates. The commercial site used 24 July while the residential and combined series used 3 July. Matching 14 dates still permits differences in older statistical states.')
start('How uncertain are the paired differences?','Pooled CV minus persistence RMSE (µg/m³) on 41 matched origins. Each dot and interval uses the same paired observations.')
for j in range(3):
 ax=fig.add_axes([.108+.303*j,.225,.237,.47])
 g=C[(C['sample']=='origin')&(C.method=='pooled')&(C.reference=='Persistence')&(C.block_days==21)].set_index('series').loc[tags[j::3]]
 ax.axvline(0,ls='--',c='#7B8D99',lw=1)
 for i,r in enumerate(g.itertuples()):
  color=teal if r.delta<0 else rust
  ax.hlines(2-i,r.lower,r.upper,color=color,lw=2);ax.scatter(r.delta,2-i,c=color,s=42,zorder=3)
  ax.text(r.delta,2-i+.15,fmt(r.delta),ha='center',fontsize=9)
 ax.set_yticks(range(3),['Mean','C','R']);ax.set_ylim(-.45,2.5);ax.set_title(pol[j],weight='bold');ax.grid(axis='x',alpha=.15)
fig.text(.055,.15,'Figure 1    /    R = residential, C = commercial. Horizontal scales differ by pollutant.',weight='bold')
end('03_intervals','Intervals use 5,000 paired resamples of 21-day blocks anchored on 1 July. None of the four gains excludes zero. Few blocks and overlapping series limit inference. The intervals are unadjusted for multiple comparisons.')
start('Sampling gaps and forecast accuracy','Relative RMSE reduction against persistence on matched origins. Positive values favour pooled CV.')
for j in range(3):
 ax=fig.add_axes([.079+.306*j,.237,.255,.445]);ax.axhline(0,c=ink,lw=.7)
 for l,k in enumerate(samples[-3:]):
  g=select(k).iloc[j::3];v=100*(1-g.pooled/g.Persistence)
  bars=ax.bar(np.arange(3)+.26*(l-1),v,.245,color=[teal,blue,rust][l],label=['3 days (16)','4 days (18)','5–7 days (7)'][l])
  ax.bar_label(bars,fmt='%.1f',rotation=90,padding=3,fontsize=8)
 ax.set_title(pol[j],weight='bold');ax.set_xticks(range(3),['R','C','Mean']);ax.margins(y=.28);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
fig.legend(*ax.get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.135),ncol=3,frameon=False)
end('04_gaps','Pooled CV beat persistence in seven of nine series after three days, none after four days and all nine after five to seven days. These groups cover different dates and pollution conditions. They cannot isolate the effect of the gap.')
start('Sensitivity to removing a single target','Two-site PM₁₀ on 42 common dates. Each point shows the RMSE difference after omitting one date (µg/m³).')
x=pd.read_csv(O/'influence.csv',parse_dates=['omitted']);x=x[(x.series=='Mean_PM10')&(x.comparator=='Persistence')]
ax=fig.add_axes([.108,.25,.815,.47]);ax.axhline(0,c=ink);ax.axhline(x.full_delta.iloc[0],ls='--',c=blue,label='All 42 dates (+0.208)')
ax.scatter(x.omitted,x.remaining_delta,c=np.where(x.reversal,teal,blue),s=35)
for i,r in enumerate(x[x.reversal].itertuples()):ax.annotate(r.omitted.strftime('%d %b'),(r.omitted,r.remaining_delta),xytext=(0,-18),textcoords='offset points',ha='center',weight='bold')
ax.set_ylim(bottom=-.32);ax.set_ylabel('Pooled CV minus persistence');ax.legend(frameon=False);ax.grid(axis='y',alpha=.15)
fig.text(.055,.16,'Figure 3    /    Removing 3 July, 27 July or 13 November changes the sign of the difference.',weight='bold')
end('05_influence','Persistence led on 42 targets. Pooled CV led by 0.187 µg/m³ on 41 matched origins. Persistence led again when all 14 prior dates were matched. The ranking is sensitive to a few dates.')
start('Does the ensemble require a known sampling date?','Original ensembles with a positive Prophet weight. RMSE is shown for 41 matched origins in µg/m³.')
ids=['R_SO2','C_NO2','Mean_SO2','Mean_NO2']
table(['Series','Prophet weight','Original','Without Prophet','Pooled CV'],[[series[tags.index(k)],v,fmt(q.loc[k,'original']),fmt(q.loc[k,'original_no_date']),fmt(q.loc[k,'pooled'])] for k,v in zip(ids,['37.2%','80.0%','43.8%','100.0%'])],[.055,.487,.89,.25],[.25,.18,.16,.23,.18])
for y,title,desc in [(.418,'Standalone Prophet','The model uses the target sampling date. Interpret its forecasts as conditional on a known schedule.'),(.317,'Original ensembles','We removed Prophet and rescaled the remaining weights proportionally. The dash marks a 100% Prophet solution with no remaining member.'),(.203,'Updated ensembles','None of the 27 selected CV solutions placed positive weight on Prophet. Their point forecasts are unchanged when Prophet is omitted.')]:
 fig.text(.055,y,title,weight='bold',color=teal);fig.text(.055,y-.036,fill(desc,136),va='top')
end('06_schedule','This is a sensitivity calculation with frozen predictions. It does not reproduce a new selection procedure that excludes Prophet from the original candidate pool.')
start('Separating refitting from seasonal weighting','RMSE changes on 41 matched origins (µg/m³). Negative values favour the later step. Small differences reflect rounding.')
g=q.copy();g['fit']=g.old_weights_refit-g.original;g['select']=g.pooled-g.old_weights_refit;g['balance']=g.balanced_fixed-g.pooled;g['robust']=g.worst_fixed-g.pooled;g['switch']=g.worst-g.worst_fixed
table(['Series','Refit','Reselect','Balanced','Worst fixed','Switch'],vals(g,['fit','select','balance','robust','switch']),[.055,.295,.89,.45],[.25]+[.15]*5)
fig.text(.055,.246,'Table 4    /    Refit retains original weights. Reselect updates members and weights using pooled CV.',weight='bold')
fig.text(.055,.195,fill('Balanced and Worst fixed each compare against pooled calibration with the same members. Switch measures the additional change from allowing worst-season selection to change membership. Only residential NO₂ switched, from E9 to E6.',139),linespacing=1.35)
end('07_protocol','The refit used a longer history and a fixed 25-epoch neural schedule. Validation seasons were used to tune weights. July–December testing contains no March–May dates and only December for winter.')
pdf.close()
preview=Image.new('RGB',(990,4*352),'white')
for j,path in enumerate(sorted(O.glob('0*.png'))):
 im=Image.open(path);im.thumbnail((495,352));preview.paste(im,(j%2*495,j//2*352))
preview.save(O/'preview.jpg')
log('Seven-page matched interval report generated with comparative tables and figures.')
