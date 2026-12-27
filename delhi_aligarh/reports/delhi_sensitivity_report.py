from pathlib import Path
import numpy as np,pandas as pd,zipfile
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
p=Path('reports/delhi_sensitivity')
s=pd.read_csv(p/'comparison.csv');f=pd.read_csv(p/'selected_forecasts.csv.gz')
fig,axs=plt.subplots(2,2,figsize=(10,6),layout='constrained')
for i,h in enumerate([1,24]):
 for j,pm in enumerate(['PM25','PM10']):
  a=axs[i,j];v=s[(s.lead==h)&s.series.str.endswith(pm)]
  a.axvline(0,color='#b25636',ls='--')
  for k,r in enumerate(v.itertuples()):
   a.plot([r.lower,r.upper],[k,k],color='#315472',lw=2)
   a.scatter(r.delta,k,color='#087965' if r.delta<0 else '#b25636',s=48,zorder=3)
  a.set(yticks=range(4),yticklabels=['R1','R2','R3','Delhi'],ylim=(3.6,-.6),title=['PM₂.₅','PM₁₀'][j]+'   /   '+['one hour','following midnight'][i])
  a.spines[['right','top']].set_visible(False)
fig.suptitle('Change in RMSE after screening inputs and flooring forecasts at zero',fontsize=15)
fig.supxlabel('Revised minus original RMSE (µg/m³)   •   Lower is better   •   Paired 95% weekly block intervals',fontsize=11)
fig.savefig(p/'comparison.png',dpi=220)
for r in s.itertuples():
 g=f[(f.series==r.series)&(f.lead==r.lead)]
 for method in ['floor','both']:
  x=pd.read_csv(p/f'{method}_{r.series}_{r.lead}.csv.gz')
  assert (x.iloc[:,1:]>=0).all().all()
  assert np.array_equal(pd.to_datetime(x.time_IST),pd.to_datetime(g.time_IST))
  np.testing.assert_allclose(x.actual,g.observed)
  np.testing.assert_allclose(x.selected,g[method])
  np.testing.assert_allclose(np.mean((x.actual-x.selected)**2)**.5,getattr(r,method))
(p/'README.md').write_text("""# Delhi forecast sensitivity study

The original forecasts, validation-selected models and weights are frozen. This analysis follows inspection of the test period. Use it as a sensitivity study, not independent confirmation. The test targets remain the original measured means. No measured value was deleted or edited. All concentration errors are in micrograms per cubic metre.

## Variants

- original uses the archived input and predictions.
- floor sets each reported prediction below zero to zero after any model combination. Component predictions entering an ensemble remain raw. This is the recommended physical constraint.
- screen uses a second input history. With the original paired coverage and flatline rules, compare the highest station value to the second highest for each region, pollutant and hour. If the maximum exceeds three times the runner-up and the gap exceeds both 100 and its 2019–2023 regional 99th percentile, replace only that maximum with the runner-up for constructing predictor histories. Recompute Delhi with fixed 4, 16 and 13 station weights. The rule uses contemporary and historical data only. The thresholds are exploratory. A flag is not proof of a faulty measurement.
- both applies the output floor to the screen forecasts. Use floor and both CSVs for nonnegative predictions. The unbounded variants are diagnostics only.

## Results

comparison.csv gives original, floor, screen and both RMSE for the selected models. Delta is both minus original. Positive gain_pct indicates improvement. Lower and upper are unadjusted paired percentile intervals using 2,000 resamples of nonempty 7-day blocks from 1 January 2025. Only hourly citywide PM2.5 excludes zero among 16 comparisons. Intervals do not account for choosing the screen after seeing the test data.

All eight hourly comparisons improve slightly. Midnight changes are small and mixed. The original primary scores remain the paper benchmark. PM10 ARIMA citywide hourly RMSE falls from 28.3175 to 27.4293 with the floor alone. Report raw and bounded results separately.

At 08:00 IST on 9 August 2025, DTU PM2.5 was 941.18 compared with 53 at the next highest reporting R2 site. The screened predictor mean was 21.55 instead of 80.77. At 10:00 the R2 forecast changed from -7.95 to 17.25 versus 17.30 observed. The floor alone gives zero. That event motivated investigation and is not independent evidence. No primary regulator quality flags were available to authenticate individual readings.

## Files

all_metrics.csv includes two benchmarks, nine standalone models and eight combinations per series, horizon and variant. The selected column identifies the original locked choice. One-hour weights are the primary Bayesian weights. At 24 hours the robust weights are used with seed-averaged neural predictions. Negative predictions are logged separately. Station flags span the full period. screen.csv gives counts by split. The station list uses 2019–2023 reporting, verified identical to the fitted panel.

Run from the local project root using the original dataset and checkpoints. Run reports/delhi_spikes.py, reports/delhi_replay_stats.py, reports/delhi_replay_nn.py, reports/delhi_score_sensitivity.py and reports/delhi_sensitivity_report.py in order. Use chess for the neural script and tfenv for the other scripts. The archive omits raw data and trained models.
""",encoding='utf8')
with zipfile.ZipFile(p.parent/'Delhi_sensitivity.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
 for a in p.iterdir():
  if a.suffix in ['.csv','.gz','.md','.png']:z.write(a,a.name)
 for n in ['delhi_spikes','delhi_replay_stats','delhi_replay_nn','delhi_score_sensitivity','delhi_sensitivity_report']:
  a=p.parent/(n+'.py');z.write(a,'reports/'+a.name)
with zipfile.ZipFile(p.parent/'Delhi_sensitivity.zip') as z:assert z.testzip() is None
print('32 exports verified')

