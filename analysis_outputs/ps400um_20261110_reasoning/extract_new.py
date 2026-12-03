from pathlib import Path
import csv,json
import numpy as np
import pandas as pd
W=Path(__file__).resolve().parent
ROOT=W.parents[1]
p=ROOT/'기본연구202611/PS400um/raw_20261110_151357_8a010638_new_tube_8thmode.csv'
meta={}
with p.open(encoding='utf-8-sig') as f:
    for row in csv.reader(f):
        if row[0].startswith('# Metadata'):meta[row[1]]=','.join(row[2:])
        else:break
cols=['Time_s','Frequency_Hz','PLL_FrequencyCommand_Hz','FlowDirection','PressureCommand_A_V','PressureCommand_B_V','MeasuredPressure_A_kPa','MeasuredPressure_B_kPa','MeasuredDifferentialPressure_kPa','Amplitude_R_V','Phase_deg','PLL_LockStatus']
df=pd.read_csv(p,comment='#',usecols=cols,low_memory=False,float_precision='round_trip')
t=df.Time_s.to_numpy();y=df.Frequency_Hz.to_numpy();d=df.FlowDirection.fillna('None').to_numpy()
pa=df.PressureCommand_A_V.to_numpy();pb=df.PressureCommand_B_V.to_numpy()
changes=np.r_[0,np.flatnonzero((d[1:]!=d[:-1])|(np.diff(pa)!=0)|(np.diff(pb)!=0))+1,len(t)]
segments=[]
for a,b in zip(changes[:-1],changes[1:]):
    segments.append({'segment':len(segments),'start_s':float(t[a]),'end_s':float(t[b-1]),'direction':str(d[a]),'A_V':float(pa[a]),'B_V':float(pb[a]),'pressure_median_kPa':None if df.MeasuredDifferentialPressure_kPa.iloc[a:b].isna().all() else float(df.MeasuredDifferentialPressure_kPa.iloc[a:b].median())})
out={'file':p.name,'n':len(t),'duration_s':float(t[-1]),'dt_median_s':float(np.median(np.diff(t))),'frequency_nan_count':int(np.sum(~np.isfinite(y))),'segments':segments,'metadata':meta,
     'amplitude_valid':int(df.Amplitude_R_V.notna().sum()),'phase_valid':int(df.Phase_deg.notna().sum()),'lock_valid':int(df.PLL_LockStatus.notna().sum()),'frequency_command_max_abs_difference_Hz':float(np.max(np.abs(y-df.PLL_FrequencyCommand_Hz.to_numpy())))}
np.savez(W/'new_raw.npz',t=t,y=y)
(W/'new_metadata.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in out.items() if k!='metadata'},ensure_ascii=False,indent=2))
