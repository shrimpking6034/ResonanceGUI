from pathlib import Path
import json
import numpy as np
import pandas as pd
OUT=Path(__file__).resolve().parent
df=pd.read_csv(OUT/'event_metrics_draft.csv')
summaries=[]
df['representative']=False
for (condition,direction),g in df.groupby(['condition','direction'],sort=False):
    r={'condition':condition,'direction':direction,'n_passages':len(g)}
    for col in ['duration_s','signed_peak_Hz','peak_to_peak_Hz','signed_peak_ppm','duration_05pct_s','duration_20pct_s','baseline_Hz','baseline_resid_rms_Hz']:
        for stat,value in [('median',g[col].median()),('q25',g[col].quantile(.25)),('q75',g[col].quantile(.75)),('min',g[col].min()),('max',g[col].max())]:
            r[f'{col}_{stat}']=float(value)
    # Closest to the joint group median, with each dimension scaled by its IQR.
    score=np.zeros(len(g))
    for col in ['duration_s','signed_peak_Hz']:
        scale=max(float(g[col].quantile(.75)-g[col].quantile(.25)),1e-6)
        score+=((g[col].to_numpy()-g[col].median())/scale)**2
    i=g.index[np.argmin(score)]
    df.loc[i,'representative']=True
    r['representative_segment']=int(df.loc[i,'segment'])
    r['representative_start_s']=float(df.loc[i,'start_s'])
    r['representative_end_s']=float(df.loc[i,'end_s'])
    summaries.append(r)
df.to_csv(OUT/'event_metrics.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(summaries).to_csv(OUT/'condition_summary.csv',index=False,encoding='utf-8-sig')
(OUT/'summary.json').write_text(json.dumps(summaries,indent=2),encoding='utf-8')
print(pd.DataFrame(summaries)[['condition','direction','n_passages','duration_s_median','duration_s_q25','duration_s_q75','signed_peak_Hz_median','signed_peak_ppm_median','peak_to_peak_Hz_median','representative_segment']].to_string(index=False))
assert len(df)==46
assert df.representative.sum()==6
assert (df.start_s>df.boundary_search_start_s+.002).all()
assert (df.end_s<df.boundary_search_end_s-.002).all()
assert (df.duration_s>0).all()
assert df.loc[df.condition!='new10','major_peak_count'].eq(8).all()
print('Checks passed: 46 complete passages, 6 representatives, no search-boundary clipping, 8 upward lobes per mode-8 passage.')
