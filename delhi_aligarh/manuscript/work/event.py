import pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
a=pd.read_csv('reports/delhi_sensitivity/selected_forecasts.csv.gz')
a=a[(a.series=='R2_PM25')&(a.lead==1)&a.time_IST.str.startswith('2025-08-09')].copy()
a.index=pd.to_datetime(a.time_IST).dt.hour
a=a.loc[5:14]
print(a.loc[10])
fig,ax=plt.subplots(figsize=(8,3.1),layout='constrained')
for k,c,l,m in [('observed','#172840','Observed','o'),('original','#c45019','Primary forecast','s'),('both','#007b79','Screen + floor','^')]:
 ax.plot(a.index,a[k],m+'-' if k!='both' else '^--',color=c,label=l,ms=5)
ax.axhline(0,color='gray',lw=.7)
ax.scatter(10,0,color='#78358f',marker='D',label='Floor alone at 10:00',zorder=5)
ax.set(xticks=a.index,xlabel='Hour (IST) on 9 August 2025',ylabel='R2 PM₂.₅ (µg/m³)')
ax.spines[['top','right']].set_visible(False)
ax.legend(loc='lower center',bbox_to_anchor=(.5,1),ncol=4,fontsize=9,frameon=False)
fig.savefig('manuscript/work/event.png',dpi=300)
