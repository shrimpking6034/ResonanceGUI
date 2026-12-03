"""Validate already imported real runs without starting duplicate CSV imports."""
import gc
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from particle_review_io import load_review_csv
from particle_review_core import Settings
from particle_detection import DetectionOptions,detect_offline
from benchmark_particle_review import process_peak_memory_bytes

folder=Path(__file__).resolve().parent
output=folder/'tail_validation.json'
rows=json.loads(output.read_text(encoding='utf-8')) if output.exists() else []
done={row['file'] for row in rows}
for name in pd.read_csv(folder/'timings.csv').file:
    if name in done:continue
    data,_=load_review_csv(ROOT/'PS400um_pingpong'/name)
    last=float(data.Time_s.iloc[-1]);start=max(float(data.Time_s.iloc[0]),last-180)
    left=int(np.searchsorted(data.Time_s.to_numpy(),start))
    sample=data.iloc[left:]
    frozen=json.loads((folder/(Path(name).stem+'_report.json')).read_text(encoding='utf-8'))['thresholds']
    settings=Settings(analyze_start=start+18,analyze_end=last)
    started=time.perf_counter();fast,_,report=detect_offline(sample,settings,thresholds=frozen)
    fast_s=time.perf_counter()-started
    started=time.perf_counter();replay,_,_=detect_offline(sample,settings,
        DetectionOptions(processing='replay'),thresholds=frozen)
    replay_s=time.perf_counter()-started
    match=len(fast)==len(replay) and all(abs(a['time_s']-b['time_s'])<=.002 for a,b in zip(fast,replay))
    row=dict(file=name,fast_count=len(fast),replay_count=len(replay),match=match,
        fast_s=fast_s,replay_s=replay_s,max_time_error_s=max((abs(a['time_s']-b['time_s']) for a,b in zip(fast,replay)),default=0.) if match else None,
        max_prominence_error_hz=max((abs(a['depth_hz']-b['depth_hz']) for a,b in zip(fast,replay)),default=0.) if match else None,
        signal_quality=report['signal_quality'],process_peak_working_set_bytes=process_peak_memory_bytes())
    rows.append(row);output.write_text(json.dumps(rows,indent=2),encoding='utf-8')
    print(json.dumps(row),flush=True)
    del data,sample;gc.collect()
if not all(row['match'] for row in rows):raise SystemExit('Tail parity failure')

if '--full' in sys.argv:
    complete=[]
    for name in pd.read_csv(folder/'timings.csv').file:
        data,_=load_review_csv(ROOT/'PS400um_pingpong'/name)
        origin=float(data.Time_s.iloc[0]);settings=Settings(reference_start=origin+.6,reference_end=origin+7.4)
        started=time.perf_counter();events,_,report=detect_offline(data,settings)
        elapsed=time.perf_counter()-started
        expected=pd.read_csv(folder/(Path(name).stem+'_events.csv'))
        match=len(events)==len(expected) and all(abs(event['time_s']-saved)<=.002
            for event,saved in zip(events,expected.time_s))
        row=dict(file=name,rows=len(data),events=len(events),fast_s=elapsed,
            matches_prior_full_run=match,signal_quality=report['signal_quality'],
            process_peak_working_set_bytes=process_peak_memory_bytes())
        complete.append(row);print(json.dumps(row),flush=True)
        (folder/'current_full_validation.json').write_text(json.dumps(complete,indent=2),encoding='utf-8')
        del data;gc.collect()
    if not all(row['matches_prior_full_run'] for row in complete):raise SystemExit('Full parity failure')
