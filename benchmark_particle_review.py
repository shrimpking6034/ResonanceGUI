"""Benchmark real CSV imports and compare block detection with live-style replay."""
import argparse
import gc
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from particle_review_io import load_review_csv
from particle_review_core import Settings
from particle_detection import DetectionOptions, detect_offline


def process_peak_memory_bytes():
    """Windows peak working set for the entire benchmark process, including mmap."""
    import ctypes
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_=[('cb',wintypes.DWORD),('faults',wintypes.DWORD)]+[
            (name,ctypes.c_size_t) for name in ('peak','working','peak_paged','paged',
                'peak_nonpaged','nonpaged','pagefile','peak_pagefile')]
    kernel=ctypes.WinDLL('kernel32');kernel.GetCurrentProcess.restype=ctypes.c_void_p
    api=ctypes.WinDLL('psapi');api.GetProcessMemoryInfo.argtypes=[ctypes.c_void_p,ctypes.c_void_p,wintypes.DWORD]
    counters=Counters();counters.cb=ctypes.sizeof(counters)
    if not api.GetProcessMemoryInfo(kernel.GetCurrentProcess(),ctypes.byref(counters),counters.cb):
        raise ctypes.WinError()
    return int(counters.peak)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--last',type=int,default=5)
    parser.add_argument('--reference-seconds',type=float,default=120)
    parser.add_argument('--output',type=Path,default=Path('analysis/particle_review_benchmark'))
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    files=sorted(args.folder.glob('raw_*.csv'),key=lambda path:path.stat().st_mtime)[-args.last:]
    results=[]
    for path in files:
        print(f'Importing {path.name}',flush=True)
        started=time.perf_counter();data,metadata=load_review_csv(path)
        load_s=time.perf_counter()-started
        started=time.perf_counter();warm,_=load_review_csv(path)
        warm_s=time.perf_counter()-started;del warm;gc.collect()
        print(f'Loaded {len(data):,} rows in {load_s:.2f} s; warm {warm_s:.2f} s',flush=True)
        origin=float(data.Time_s.iloc[0]);settings=Settings(reference_start=origin+.6,reference_end=origin+7.4)
        started=time.perf_counter();events,thresholds,report=detect_offline(data,settings)
        fast_s=time.perf_counter()-started
        count=np.searchsorted(data.Time_s.to_numpy(),origin+args.reference_seconds,side='right')
        sample=data.iloc[:count]
        started=time.perf_counter();fast,_,_=detect_offline(sample,settings,thresholds=thresholds)
        reference_fast_s=time.perf_counter()-started
        started=time.perf_counter();replay,_,_=detect_offline(sample,settings,
            DetectionOptions(processing='replay'),thresholds=thresholds)
        replay_s=time.perf_counter()-started
        correspondence=(len(fast)==len(replay) and all(abs(a['time_s']-b['time_s'])<=.002 for a,b in zip(fast,replay)))
        row=dict(file=path.name,rows=len(data),duration_s=float(data.Time_s.iloc[-1]-origin),
                 first_import_s=load_s,cached_import_s=warm_s,fast_full_s=fast_s,event_count=len(events),
                 reference_duration_s=args.reference_seconds,reference_fast_s=reference_fast_s,
                 reference_replay_s=replay_s,reference_fast_count=len(fast),reference_replay_count=len(replay),
                 reference_events_match=correspondence,
                 process_peak_working_set_bytes=process_peak_memory_bytes(),
                 reference_max_time_error_s=max((abs(a['time_s']-b['time_s']) for a,b in zip(fast,replay)),default=0.) if correspondence else None)
        results.append(row)
        pd.DataFrame(events).to_csv(args.output/(path.stem+'_events.csv'),index=False,encoding='utf-8-sig')
        (args.output/(path.stem+'_report.json')).write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        pd.DataFrame(results).to_csv(args.output/'timings.csv',index=False,encoding='utf-8-sig')
        print(json.dumps(row),flush=True)
        del data,sample;gc.collect()
    if not all(row['reference_events_match'] for row in results):
        raise SystemExit('Block/replay discrepancy: inspect timings.csv before accepting the optimization.')


if __name__=='__main__':main()
