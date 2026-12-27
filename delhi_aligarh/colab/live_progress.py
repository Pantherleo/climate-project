"""VS Code progress view for the Delhi batch. No training or remote calls."""
import csv, time, re, msvcrt, sys
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
run=root/'reports/runs/delhi_local'
folder=root/(run/'status.txt').read_text().splitlines()[0]
target=root/'LIVE_TRAINING.txt'
lock=open(run/'monitor.lock','a+b')
msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
models='XGB RF ARIMA Prophet HW CNN LSTM BiLSTM CNN_LSTM'.split()
series=[r+'_'+p for r in ('R1','R2','R3','Delhi') for p in ('PM25','PM10')]
cache={}
def render():
    log=(run/'training.log').read_text(errors='replace').splitlines()
    failures={p.stem for p in folder.glob('*.error')}
    for p in folder.glob('*.npz'):
        if p.stem in cache or not p.with_suffix('.model').exists():continue
        with np.load(p) as z:
            if np.isfinite(z['pred']).all() and np.isfinite(z['rmse']):
                cache[p.stem]=(float(z['rmse']),float(z['seconds']))
    n=len(cache)
    active=[]
    for line in log:
        match=re.search(r'Fitting (\w+)',line)
        if match and match[1] not in cache and match[1] not in failures:
            active.append(match[1])
    final=(run/'status.txt').read_text().splitlines()[-1]
    ended='exit codes' in final or 'Launch failed' in final
    stale=time.time()-(run/'training.log').stat().st_mtime>900
    state='COMPLETE' if n==72 else 'STOPPED / CHECK ERRORS' if ended else 'NO NEW LOG FOR 15+ MIN' if stale else 'IN PROGRESS'
    lines=['DELHI   /   ONE-HOUR FORECASTS                          '+state,
           time.strftime('Updated %d %b %Y  %H:%M:%S local time')+'     Refresh every 30 seconds',
           '',f"[{'#'*(n//2)}{'-'*(36-n//2)}]   {n}/72   {n/72:.1%}   |   {len(failures)} errors",
           'Last reported fits   '+(', '.join(active[-2:]) if active and not ended else '-'),
           '', 'VALIDATION RMSE (ug/m3)   |   January - June 2024   |   Lower is better',
           'Training 2019-2023. July-December 2024 reserved for calibration.',
           '2025-June 2026 test observations excluded.','',
           'Model          Southwest       North/Central     East/South        Delhi',
           '               PM2.5    PM10    PM2.5    PM10    PM2.5    PM10    PM2.5    PM10']
    for m in models:
        row=f'{m:<12}'
        for s in series:
            k=s+'_'+m
            val=f'{cache[k][0]:.2f}' if k in cache else 'ERROR' if k in failures else 'RUN' if k in active and not ended else '-'
            row+=f'{val:>8}'
        lines.append(row)
    lines+=['','Region         R1 (4)          R2 (16)         R3 (13)         Weighted',
            'Min stations   3               12              10              All regions',
            '', 'RECENT TRAINING EVENTS',*log[-6:],'','Checkpoints   '+str(folder),'Diagnostics   '+str(run/'diagnostics.log')]
    if failures:lines+=['Errors   '+', '.join(sorted(failures))]
    if ended:lines.append(final)
    tmp=run/'live.tmp'
    tmp.write_text('\n'.join(lines)+'\n',encoding='utf8')
    tmp.replace(target)
    return ended or n==72
while True:
    try:
        if render() or '--once' in sys.argv: break
    except (OSError,ValueError) as e:print(time.ctime(),e,flush=True)
    time.sleep(30)
