import csv,json
from pathlib import Path
import numpy as np
import pandas as pd

W=Path(__file__).resolve().parent
ROOT=W.parents[1]
OUT=ROOT/'output/pdf/ps400um_20261106/raw_english_graphs'
OUT.mkdir(exist_ok=True)
with (W/'event_metrics.csv').open(encoding='utf-8-sig') as f:
    rows=[r for r in csv.DictReader(f) if r['representative']=='True']
manifest=[]
for ki,key in enumerate(['old8','new8','new10']):
    selected=[r for r in rows if r['condition']==key]
    source=ROOT/'기본연구202611/PS400um'/selected[0]['source_file']
    windows={r['direction']:(float(r['start_s'])-(.24 if r['direction']=='left' else .18),float(r['start_s'])+(3.40 if r['direction']=='left' else 1.18)) for r in selected}
    parts={d:[] for d in windows}
    for chunk in pd.read_csv(source,comment='#',usecols=['Time_s','Frequency_Hz'],chunksize=250000,float_precision='round_trip'):
        for d,(a,b) in windows.items():
            part=chunk.loc[(chunk.Time_s>=a)&(chunk.Time_s<=b),['Time_s','Frequency_Hz']]
            if len(part):parts[d].append(part)
        if chunk.Time_s.iloc[-1]>max(b for a,b in windows.values()):break
    cached=np.load(W/f'{key}_raw.npz')
    for di,d in enumerate(['left','right']):
        df=pd.concat(parts[d],ignore_index=True)
        assert df.notna().all().all()
        # Cross-check the independent original-CSV read against the prior raw extraction.
        # Decimal CSV parsing can differ at the least significant bit on a window boundary.
        # Match cached samples to the actual selected CSV endpoints within 1 ns.
        m=(cached['t']>=df.Time_s.iloc[0]-1e-9)&(cached['t']<=df.Time_s.iloc[-1]+1e-9)
        assert len(df)==np.sum(m)
        assert np.allclose(df.Time_s.to_numpy(),cached['t'][m],rtol=0,atol=1e-10)
        assert np.allclose(df.Frequency_Hz.to_numpy(),cached['y'][m],rtol=0,atol=1e-8)
        name=f'{ki*2+di+1:02d}_{key}_{d}_raw'
        df.to_csv(OUT/f'{name}.csv',index=False,encoding='utf-8-sig')
        np.savez(W/f'{name}_selected.npz',t=df.Time_s.to_numpy(),y=df.Frequency_Hz.to_numpy())
        manifest.append({'name':name,'condition':key,'direction':d,'source_file':source.name,
                         'first_Time_s':float(df.Time_s.iloc[0]),'last_Time_s':float(df.Time_s.iloc[-1]),
                         'sample_count':len(df),'median_sampling_interval_s':float(np.median(np.diff(df.Time_s))),
                         'processing':'None. Original Time_s and Frequency_Hz, without averaging, filtering, baseline subtraction, time shifting, or sample decimation.',
                         'selection':'Same representative passage and plot window as the previous figures; passage selection previously used processed signals.'})
(OUT/'raw_data_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(manifest,indent=2),flush=True)
