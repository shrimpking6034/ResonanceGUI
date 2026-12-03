"""Verify full transit bounds against the user's 29 s experimental example."""
import sys
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from particle_review_io import load_review_csv
from particle_review_core import Settings
from particle_detection import detect_offline

source=ROOT/'PS400um_pingpong/raw_20261123_112828_PS400um_autopingpong2.csv'
data,_=load_review_csv(source)
t=data.Time_s.to_numpy()
events,thresholds,report=detect_offline(data.iloc[:np.searchsorted(t,60)],
    Settings(reference_start=.6,reference_end=7.4))
event=min(events,key=lambda row:abs(row['time_s']-29.47))
folder=Path(__file__).resolve().parent
pd.DataFrame(events).to_csv(folder/'first_60s_events.csv',index=False,encoding='utf-8-sig')
(folder/'selected_event.json').write_text(json.dumps(event,indent=2),encoding='utf-8')
excerpt=data.iloc[np.searchsorted(t,28.5):np.searchsorted(t,30.4)][['Time_s','Frequency_Hz']]
fixture=ROOT/'testdata/mode7_outer_flanks.csv';fixture.parent.mkdir(exist_ok=True)
excerpt.to_csv(fixture,index=False,float_format='%.17g')
fixture.with_suffix('.json').write_text(json.dumps(dict(source=source.name,thresholds=thresholds,
    expected_start_range_s=[29.24,29.28],expected_end_range_s=[29.67,29.71]),indent=2),encoding='utf-8')
view=excerpt.loc[excerpt.Time_s.between(29.15,29.8)]
fig,ax=plt.subplots(figsize=(10,3.6),layout='constrained')
ax.plot(view.Time_s,view.Frequency_Hz,color='#244e86',lw=.7,label='Raw frequency')
ax.axvspan(event['event_start_s'],event['event_end_s'],color='#21a59b',alpha=.15,label='Full transit interval')
for index,key in enumerate(('event_start_s','event_end_s')):
    ax.axvline(event[key],color='#c93332',lw=1.4,label='Event boundary' if index==0 else None)
for index,key in enumerate(('first_peak_time_s','last_peak_time_s')):
    ax.axvline(event[key],color='#666666',ls='--',lw=.9,label='Outer dip minima' if index==0 else None)
ax.set(xlabel='Time (s)',ylabel='Frequency (Hz)');ax.ticklabel_format(axis='y',style='plain',useOffset=False)
ax.legend(frameon=False,loc='upper left');ax.grid(alpha=.2)
fig.savefig(folder/'full_transit_interval.png',dpi=180)
print(json.dumps(event),flush=True)

if '--full' in sys.argv:
    full,_,_=detect_offline(data,Settings(reference_start=.6,reference_end=7.4))
    old=pd.read_csv(ROOT/'analysis/particle_review_benchmark_20261123'/
        (source.stem+'_events.csv'),float_precision='round_trip')
    same_count=len(full)==len(old)
    same_times=same_count and np.allclose([row['time_s'] for row in full],old.time_s,rtol=0,atol=1e-9)
    same_depths=same_count and np.allclose([row['depth_hz'] for row in full],old.depth_hz,rtol=0,atol=1e-9)
    expanded=same_count and all(row['event_start_s']<start and row['event_end_s']>end
        for row,start,end in zip(full,old.event_start_s,old.event_end_s))
    result=dict(source=source.name,old_count=len(old),new_count=len(full),
        same_detection_times=same_times,same_prominence=same_depths,all_intervals_expanded=expanded)
    (folder/'full_record_validation.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result),flush=True)
    if not all((same_count,same_times,same_depths,expanded)):raise SystemExit('Regression failure')
