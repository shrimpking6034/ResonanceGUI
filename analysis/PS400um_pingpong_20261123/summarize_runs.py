"""Summarize derived moments/transitions and render scientific comparison plots."""
import ast
from datetime import datetime,timedelta
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_runs import clean,write_json

OUT=Path(__file__).resolve().parent


def analyze(summary):
    stem=Path(summary["file"]).stem
    bins=pd.read_csv(OUT/(stem+"_1s.csv"))
    transitions=pd.read_csv(OUT/(stem+"_transitions.csv"),keep_default_na=False)
    meta=json.loads((OUT/(stem+"_metadata.json")).read_text(encoding="utf-8"))
    t_end=summary["last"]["Time_s"]
    initial=ast.literal_eval(meta["FPGA_initial_resonance_validation"])
    center=round(float(initial["frequency_hz"]),1)
    capture=float(meta["PLL_capture_range_Hz"])
    low,high=center-capture,center+capture
    direction=transitions["FlowDirection"]
    flips=transitions[direction.isin(["A_to_B","B_to_A"]) &
                      direction.ne(direction.shift())]
    last_flip=flips.iloc[-1]
    zero=transitions[(transitions["PressureCommand_A_V"]==0)&
                     (transitions["PressureCommand_B_V"]==0)&
                     (transitions["Time_s"]>last_flip["Time_s"])]
    zero_s=float(zero.iloc[-1]["Time_s"]) if len(zero) else None
    onset=summary["final_constant_start_s"]
    last30=bins[(bins.time_s>=t_end-30)&(bins.time_s<t_end-1)]
    if summary["final_constant_duration_s"]<1.:
        onset=None
    rows=[]
    for begin,end,name in ((t_end-300,t_end-120,"minus_300_to_120s"),
                           (t_end-120,t_end-60,"minus_120_to_60s"),
                           (t_end-60,t_end-1,"last_60s"),
                           (last_flip["Time_s"]+2,(zero_s or t_end)-1,"last_direction_settled")):
        window=bins[(bins.time_s>=begin)&(bins.time_s<=end)]
        if not len(window):continue
        valid=window.frequency_mean_hz.notna()
        slope=np.polyfit(window.time_s[valid],window.frequency_mean_hz[valid],1)[0] if valid.sum()>1 else np.nan
        rows.append(dict(window=name,start_s=begin,end_s=end,
            min_hz=window.frequency_min_hz.min(),max_hz=window.frequency_max_hz.max(),
            trend_hz_per_s=slope,median_detrended_std_hz=window.detrended_std_hz.median(),
            measured_a_kpa=window.pressure_a_kpa.median(),measured_b_kpa=window.pressure_b_kpa.median(),
            measured_dp_kpa=window.differential_kpa.median(),max_pressure_age_s=window.pressure_age_s.max()))
    start=datetime.fromisoformat(meta["Measurement_start_timestamp_local"])
    last_five_intervals=np.diff(flips["Time_s"].tail(6))
    holding=flips.copy()
    holding["hold_until_next_reversal_s"]=holding.Time_s.shift(-1)-holding.Time_s
    intervals={}
    for tag in ("A_to_B","B_to_A"):
        intervals[tag]=holding.loc[holding.FlowDirection.eq(tag),"hold_until_next_reversal_s"].dropna().tail(6).tolist()
    result=dict(file=summary["file"],start=meta["Measurement_start_timestamp_local"],
        end=meta["Measurement_end_timestamp_local"],duration_s=t_end,
        documented_stop=meta.get("PingPong_stop_reason") or meta.get("FPGA_PLL_recording_stop_reason"),
        timeout_s=meta.get("PingPong_idle_timeout_s"),
        direction_at_last_command=summary["last_nonzero_command"]["FlowDirection"],
        last_command_a_v=summary["last_nonzero_command"]["PressureCommand_A_V"],
        last_command_b_v=summary["last_nonzero_command"]["PressureCommand_B_V"],
        last_command_measured_dp_kpa=summary["last_nonzero_command"]["MeasuredDifferentialPressure_kPa"],
        last_direction_start_s=float(last_flip.Time_s),
        last_direction_start_wall=(start+timedelta(seconds=float(last_flip.Time_s))).isoformat(),
        command_zero_s=zero_s,
        seconds_last_direction_to_command_zero=(zero_s-last_flip.Time_s) if zero_s is not None else None,
        seconds_last_direction_to_recording_end=t_end-last_flip.Time_s,
        terminal_constant_start_s=onset,
        terminal_constant_start_wall=(start+timedelta(seconds=onset)).isoformat() if onset is not None else None,
        terminal_constant_duration_s=summary["final_constant_duration_s"],
        terminal_frequency_hz=summary["final_constant_frequency_hz"],
        capture_low_hz=low,capture_high_hz=high,
        terminal_difference_to_upper_hz=summary["final_constant_frequency_hz"]-high,
        last_five_reversal_intervals_s=last_five_intervals.tolist(),
        last_six_holds_by_direction_s=intervals,
        total_direction_changes=len(flips),windows=rows,
        time_nonincreasing=summary["time_nonincreasing"],
        missing_packets=meta.get("FPGA_stream_missing_packets_verified"),
        dropped_batches=meta.get("FPGA_stream_local_dropped_batches"),
        pressure_monitor_events=meta.get("Pressure_monitor_events"),
        rows_reconcile=summary["rows"]==int(meta["Logged_row_count"]))
    return clean(result),bins,flips


def plot(analyses):
    plt.rcParams.update({"font.size":9,"axes.titlesize":10,"axes.labelsize":9})
    fig,axes=plt.subplots(5,2,figsize=(13,14),sharex=True,layout="constrained")
    for (result,bins,flips),pair in zip(analyses,axes):
        end=result["duration_s"]
        tail=bins[(bins.time_s>=end-180)&(bins.time_s<=end)]
        x=tail.time_s-end
        left,right=pair
        left.plot(x,tail.frequency_mean_hz,color="#245fbd",lw=1.,label="Mean frequency")
        left.fill_between(x,tail.frequency_min_hz,tail.frequency_max_hz,alpha=.2,color="#245fbd",label="Min-max")
        if result["terminal_constant_start_s"] is not None:
            left.axvline(result["terminal_constant_start_s"]-end,color="#b93135",ls=":",label="Constant output starts")
        top=result["capture_high_hz"]
        if tail.frequency_max_hz.max()>top-50:
            left.axhline(top,color="#b93135",ls="--",lw=.8,label="Upper capture limit")
        left.set_ylabel("Frequency (Hz)")
        right.plot(x,tail.pressure_a_kpa,color="#cb650a",lw=1.,label="Pressure A")
        right.plot(x,tail.pressure_b_kpa,color="#248451",lw=1.,label="Pressure B")
        right.set_ylabel("Measured pressure (kPa)")
        for ax in pair:
            for t in flips.Time_s[(flips.Time_s>=end-180)&(flips.Time_s<=end)]:
                ax.axvline(t-end,color="#999999",alpha=.3,lw=.7)
            ax.axvline(result["last_direction_start_s"]-end,color="#555555",ls="--",lw=.8,label="Last pressure reversal")
            ax.set_xlim(-180,0)
            ax.grid(alpha=.2)
            ax.ticklabel_format(useOffset=False,axis="y")
            ax.set_title(result["start"].replace("T"," ")[:16])
            ax.legend(fontsize=7,loc="best")
    for ax in axes[-1]:
        ax.set_xlabel("Time relative to recording end (s)")
    fig.savefig(OUT/"final_180s_frequency_pressure.png",dpi=180)
    plt.close(fig)


def main():
    summaries=json.loads((OUT/"summary.json").read_text(encoding="utf-8"))
    analyses=[analyze(s) for s in summaries]
    write_json(OUT/"findings.json",[r[0] for r in analyses])
    flat=[{k:v for k,v in a[0].items() if not isinstance(v,(list,dict))} for a in analyses]
    pd.DataFrame(flat).to_csv(OUT/"comparison.csv",index=False,encoding="utf-8-sig")
    plot(analyses)
    for result,_,_ in analyses:
        print(json.dumps(result,ensure_ascii=False))


if __name__=="__main__":
    main()
