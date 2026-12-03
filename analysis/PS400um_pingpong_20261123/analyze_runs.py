"""Read-only, chunked audit of the five most recent PS400um raw recordings."""
import ast
import csv
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
COLS = ["Time_s", "Frequency_Hz", "PressureCommand_A_V", "PressureCommand_B_V",
        "FlowDirection", "SwitchState", "SwitchEvent", "MeasuredPressure_A_kPa",
        "MeasuredPressure_B_kPa", "MeasuredDifferentialPressure_kPa", "PressureSampleAge_s",
        "PressureSampleID"]
STRINGS = {"FlowDirection", "SwitchState"}


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)):
        return [clean(v) for v in value]
    if isinstance(value, (np.floating,float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def write_json(path, data):
    path.write_text(json.dumps(clean(data),ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")


def metadata(path):
    values={}
    with path.open(encoding="utf-8-sig",newline="") as handle:
        for row in csv.reader(handle):
            if row[0] != "# Metadata":
                break
            values[row[1]] = row[2] if len(row)>2 else ""
    return values,len(values)


def record(frame, index):
    return clean({key:frame.iloc[index][key] for key in COLS})


def analyze(path):
    start=time.monotonic()
    meta,skip=metadata(path)
    stem=path.stem
    write_json(OUT/(stem+"_metadata.json"),meta)
    dtype={c:("str" if c in STRINGS else "float64") for c in COLS}
    seconds={}; transitions=[]; events=[]
    previous=None; first=None; last=None; last_nonzero=None
    row_count=0; bad_time=0; min_dt=float("inf"); max_dt=0.
    fmin=float("inf"); fmax=-float("inf"); f_nonfinite=0
    previous_f=None; max_jump=0.; max_jump_t=None
    final_frequency=None; constant_start=None
    for chunk_index,frame in enumerate(pd.read_csv(path,skiprows=skip,usecols=COLS,
            dtype=dtype,chunksize=400000,keep_default_na=False,na_values=["","nan"])):
        t=frame["Time_s"].to_numpy()
        f=frame["Frequency_Hz"].to_numpy()
        if first is None:
            first=record(frame,0)
        prefix_t=np.array([previous["Time_s"]]) if previous is not None else t[:1]
        dt=np.diff(np.r_[prefix_t,t])
        if previous is None:
            dt=dt[1:]
        if len(dt):
            min_dt=min(min_dt,float(dt.min())); max_dt=max(max_dt,float(dt.max()))
            bad_time+=int(np.sum(dt<=0))
        df=np.diff(np.r_[previous_f if previous_f is not None else f[0],f])
        idx=int(np.argmax(abs(df)))
        if abs(df[idx])>max_jump:
            max_jump=float(abs(df[idx]));max_jump_t=float(t[idx])
        previous_f=float(f[-1])
        f_nonfinite+=int(np.sum(~np.isfinite(f)))
        fmin=min(fmin,float(np.nanmin(f))); fmax=max(fmax,float(np.nanmax(f)))
        # Exact final constant run, independent of chunk boundaries.
        changes=np.flatnonzero(f[1:] != f[:-1])+1
        if len(changes):
            constant_start=float(t[changes[-1]])
        elif final_frequency is None or f[0] != final_frequency:
            constant_start=float(t[0])
        final_frequency=float(f[-1])
        # Command changes and physical direction tags.
        changed=np.zeros(len(frame),dtype=bool)
        for key in ("PressureCommand_A_V","PressureCommand_B_V","FlowDirection","SwitchState"):
            values=frame[key].to_numpy()
            prior=previous[key] if previous is not None else values[0]
            changed |= values != np.concatenate((np.array([prior],dtype=values.dtype),values[:-1]))
        for i in np.flatnonzero(changed):
            entry=record(frame,int(i)); entry["row_index"]=row_count+int(i)
            transitions.append(entry)
        sw=frame["SwitchEvent"].to_numpy()
        prior_sw=previous["SwitchEvent"] if previous is not None else 0.
        pulse=(sw>0)&(np.r_[prior_sw,sw[:-1]]<=0)
        for i in np.flatnonzero(pulse):
            entry=record(frame,int(i)); entry["row_index"]=row_count+int(i)
            events.append(entry)
        a=frame["PressureCommand_A_V"].to_numpy()
        b=frame["PressureCommand_B_V"].to_numpy()
        active=np.flatnonzero((abs(a)+abs(b))>1e-12)
        if len(active):
            last_nonzero=record(frame,int(active[-1]))
        # One-second moments and extrema; no raw resampling before change checks.
        bins=np.floor(t).astype(np.int64)
        starts=np.r_[0,np.flatnonzero(bins[1:]!=bins[:-1])+1]
        counts=np.diff(np.r_[starts,len(frame)])
        x=t-bins
        y=f-41000.
        arrays=[x,x*x,y,y*y,x*y]
        reduced=[np.add.reduceat(v,starts) for v in arrays]
        mins=np.minimum.reduceat(f,starts);maxs=np.maximum.reduceat(f,starts)
        measured=[]
        for key in ("MeasuredPressure_A_kPa","MeasuredPressure_B_kPa",
                    "MeasuredDifferentialPressure_kPa","PressureSampleAge_s"):
            v=frame[key].to_numpy()
            measured.extend([np.add.reduceat(np.nan_to_num(v,nan=0.),starts),
                             np.add.reduceat(np.isfinite(v).astype(int),starts)])
        for j,s in enumerate(starts):
            sec=int(bins[s])
            moment=np.array([counts[j],*[r[j] for r in reduced],
                             *[r[j] for r in measured]],dtype=float)
            if sec not in seconds:
                seconds[sec]=dict(moment=moment,fmin=float(mins[j]),fmax=float(maxs[j]),
                    a=float(a[s]),b=float(b[s]),direction=str(frame["FlowDirection"].iloc[s]),
                    state=str(frame["SwitchState"].iloc[s]))
            else:
                data=seconds[sec]
                data["moment"]+=moment
                data["fmin"]=min(data["fmin"],float(mins[j]))
                data["fmax"]=max(data["fmax"],float(maxs[j]))
        row_count+=len(frame)
        previous=record(frame,-1)
        last=previous
        if chunk_index%10==0:
            print(f"{path.name}: {row_count:,} rows / t={t[-1]:.1f} s / {time.monotonic()-start:.1f} s",flush=True)
    bins_out=[]
    for sec,data in sorted(seconds.items()):
        n,sx,sxx,sy,syy,sxy,*pressure=data["moment"]
        variance=max(0.,syy/n-(sy/n)**2)
        xx=sxx-sx*sx/n
        xy=sxy-sx*sy/n
        slope=xy/xx if xx>0 else 0.
        residual=max(0.,(syy-sy*sy/n-xy*slope)/n)
        row=dict(time_s=sec+.5,samples=int(n),frequency_mean_hz=41000.+sy/n,
            frequency_min_hz=data["fmin"],frequency_max_hz=data["fmax"],
            std_hz=variance**.5,detrended_std_hz=residual**.5,slope_hz_per_s=slope,
            command_a_v=data["a"],command_b_v=data["b"],direction=data["direction"],state=data["state"])
        for i,key in enumerate(("pressure_a_kpa","pressure_b_kpa","differential_kpa","pressure_age_s")):
            total,count=pressure[2*i:2*i+2]
            row[key]=total/count if count>0 else float("nan")
        bins_out.append(row)
    pd.DataFrame(bins_out).to_csv(OUT/(stem+"_1s.csv"),index=False)
    pd.DataFrame(transitions).to_csv(OUT/(stem+"_transitions.csv"),index=False)
    pd.DataFrame(events).to_csv(OUT/(stem+"_events.csv"),index=False)
    summary=dict(file=path.name,bytes=path.stat().st_size,rows=row_count,first=first,last=last,
        last_nonzero_command=last_nonzero,frequency_min_hz=fmin,frequency_max_hz=fmax,
        frequency_nonfinite=f_nonfinite,time_nonincreasing=bad_time,min_dt_s=min_dt,max_dt_s=max_dt,
        largest_adjacent_frequency_jump_hz=max_jump,largest_jump_t_s=max_jump_t,
        final_constant_frequency_hz=final_frequency,final_constant_start_s=constant_start,
        final_constant_duration_s=last["Time_s"]-constant_start,
        command_transition_count=len(transitions),switch_event_runs=len(events),
        last_event=events[-1] if events else None,last_transition=transitions[-1] if transitions else None,
        metadata={k:meta.get(k) for k in (
            "Measurement_start_timestamp_local","Measurement_end_timestamp_local","PingPong_stop_reason",
            "PingPong_idle_timeout_s","PingPong_zero_output_succeeded","FPGA_PLL_recording_stop_reason",
            "FPGA_capture_boundary_seen","FPGA_PLL_delay_strategy","Received_sample_count","Logged_row_count",
            "FPGA_stream_missing_packets_verified","FPGA_stream_local_dropped_batches","FPGA_stream_warnings",
            "PLL_capture_range_Hz","FPGA_initial_resonance_validation","Pressure_monitor_events",
            "Mounting_condition","Fluid","FPGA_AGC_enabled","FPGA_PLL_delay_turns")},
        elapsed_analysis_s=time.monotonic()-start)
    write_json(OUT/(stem+"_summary.json"),summary)
    print("COMPLETE "+path.name+" "+json.dumps(clean(summary),ensure_ascii=False),flush=True)
    return summary


def main():
    files=sorted((ROOT/"PS400um_pingpong").glob("*.csv"),key=lambda p:p.stat().st_mtime)[-5:]
    summaries=[]
    for path in files:
        cached=OUT/(path.stem+"_summary.json")
        if cached.exists():
            result=json.loads(cached.read_text(encoding="utf-8"))
            if result["bytes"]==path.stat().st_size:
                summaries.append(result)
                continue
        summaries.append(analyze(path))
    write_json(OUT/"summary.json",summaries)


if __name__=="__main__":
    main()
