import csv, json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / '기본연구202611/PS400um'
OUT = Path(__file__).resolve().parent
for key, pattern in [('old8','*old_tube.csv'),('new8','*8th_new_tube.csv'),('new10','*10th_mode.csv')]:
    p = next(SRC.glob(pattern))
    meta = {}
    with p.open(encoding='utf-8-sig') as f:
        for row in csv.reader(f):
            if row[0].startswith('# Metadata'):
                meta[row[1]] = ','.join(row[2:])
            else:
                break
    cols = ['Time_s','Frequency_Hz','FlowDirection','PressureCommand_A_V','PressureCommand_B_V','SwitchEvent','MeasuredDifferentialPressure_kPa']
    if (OUT/f'{key}_metadata.json').exists():
        continue
    df = pd.read_csv(p, comment='#', usecols=cols, low_memory=False)
    t = df.Time_s.to_numpy()
    y = df.Frequency_Hz.to_numpy()
    d = df.FlowDirection.fillna('unknown').to_numpy()
    changes = np.r_[0, np.flatnonzero((d[1:] != d[:-1]) | (np.diff(df.PressureCommand_A_V.to_numpy()) != 0) | (np.diff(df.PressureCommand_B_V.to_numpy()) != 0))+1, len(t)]
    segments=[]
    for a,b in zip(changes[:-1],changes[1:]):
        segments.append({'start_s':float(t[a]),'end_s':float(t[b-1]),'direction':str(d[a]),'A_V':float(df.PressureCommand_A_V.iloc[a]),'B_V':float(df.PressureCommand_B_V.iloc[a]),'pressure_diff_median_kPa':float(df.MeasuredDifferentialPressure_kPa.iloc[a:b].median())})
    np.savez(OUT/f'{key}_raw.npz',t=t,y=y)
    result={'file':p.name,'n':len(t),'duration_s':float(t[-1]-t[0]),'dt_median_s':float(np.median(np.diff(t))),'nonpositive_dt_count':int(np.sum(np.diff(t)<=0)),'max_dt_s':float(np.max(np.diff(t))),'nan_frequency':int(np.sum(~np.isfinite(y))),'metadata':meta,'segments':segments}
    (OUT/f'{key}_metadata.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(key, json.dumps({k:v for k,v in result.items() if k!='metadata'},ensure_ascii=False),flush=True)
