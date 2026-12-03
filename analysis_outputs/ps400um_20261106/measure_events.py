from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter,find_peaks
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=Path(__file__).resolve().parent
events=[]
for key in ['old8','new8','new10']:
 r=np.load(OUT/f'{key}_2ms.npz');t=r['t'];y=r['y'];ys=savgol_filter(y,5,2)
 meta=json.loads((OUT/f'{key}_metadata.json').read_text(encoding='utf-8'))
 candidates=json.loads((OUT/f'{key}_candidates.json').read_text(encoding='utf-8'))
 fig,axs=plt.subplots(5,4,figsize=(20,15))
 for j,c in enumerate(candidates):
  ax=axs.flat[j];si=c['segment'];s=meta['segments'][si];tc=c['center_s']
  if key!='new10' and si==0:ax.axis('off');continue
  m=(t>max(tc-4,s['start_s']+.7))&(t<min(tc+4,s['end_s']-.15))
  ix=np.flatnonzero(m);tx=t[ix];z=ys[ix]
  if key!='new10':
   maxwidth=.40 if s['direction']=='B_to_A' else .15
   peaks,prop=find_peaks(z,prominence=.10,distance=12,width=(None,maxwidth/.002))
   # Particle trace has eight major upward lobes. No switch transient falls in this window.
   if len(peaks)>8:
    peaks=np.sort(peaks[np.argsort(prop['prominences'])[-8:]])
   a=tx[peaks[0]]-.5*(tx[peaks[1]]-tx[peaks[0]])
   b=tx[peaks[-1]]+.5*(tx[peaks[-1]]-tx[peaks[-2]])
  else:
   # A prominent negative step locates entrance; recovery locates exit.
   dz=np.gradient(z,.002)
   neg,_=find_peaks(-dz,prominence=.8,distance=100)
   # First entrance into the single particle dip (later ripples are weaker).
   strongest=neg[np.argmax(-dz[neg])]
   a=tx[strongest]
   after=np.flatnonzero((tx>a+.35)&(tx<a+3.0))
   b=tx[after[np.argmax(dz[after])]]
   peaks=np.array([],dtype=int)
  # Fit drift to two external flanks, then use signed 10% crossings.
  pre0,pre1,post0,post1=(.60,.20,.30,.70) if key=='new10' else (.45,.10,.10,.45)
  flank=((t>a-pre0)&(t<a-pre1))|((t>b+post0)&(t<b+post1))
  coef=np.polyfit(t[flank]-(a+b)/2,ys[flank],1)
  base=np.polyval(coef,t-(a+b)/2);delta=ys-base;sign=-1 if key=='new10' else 1
  em=(t>a-.15)&(t<b+(.60 if key=='new10' else .15))
  amp=float(np.max(sign*delta[em]));active=np.flatnonzero(em&(sign*delta>=.1*amp))
  ta=t[active[0]];tb=t[active[-1]]
  row={'condition':key,'segment':si,'direction':'left' if s['direction']=='B_to_A' else 'right','flow_direction':s['direction'],
       'seed_start_s':a,'seed_end_s':b,'start_s':ta,'end_s':tb,'duration_s':tb-ta,
       'signed_peak_Hz':sign*amp,'peak_to_peak_Hz':float(np.ptp(delta[em])),
       'baseline_Hz':float(np.polyval(coef,0)), 'baseline_slope_Hz_per_s':float(coef[0]),
       'baseline_resid_rms_Hz':float(np.sqrt(np.mean(delta[flank]**2))),
       'major_peak_count':len(peaks),'pressure_command_A_V':s['A_V'],'pressure_command_B_V':s['B_V'],
       'source_file':meta['file'],'flank_pre_start_s':a-pre0,'flank_pre_end_s':a-pre1,
       'flank_post_start_s':b+post0,'flank_post_end_s':b+post1,
       'boundary_search_start_s':a-.15,'boundary_search_end_s':b+(.60 if key=='new10' else .15)}
  row['signed_peak_ppm']=row['signed_peak_Hz']/row['baseline_Hz']*1e6
  for threshold in [.05,.20]:
   ac=np.flatnonzero(em&(sign*delta>=threshold*amp))
   row[f'duration_{int(threshold*100):02d}pct_s']=float(t[ac[-1]]-t[ac[0]])
  events.append(row)
  plot=(t>a-.6)&(t<b+.6)
  ax.plot(t[plot],delta[plot],lw=.8);ax.axhline(0,color='.6',lw=.5)
  ax.axvline(ta,color='red',lw=.7);ax.axvline(tb,color='red',lw=.7)
  ax.set_title(f'{si} {row["direction"]} T={row["duration_s"]:.3f} df={row["signed_peak_Hz"]:.3f} peaks={len(peaks)}',fontsize=9)
 for j in range(len(candidates),20):axs.flat[j].axis('off')
 fig.tight_layout();fig.savefig(OUT/f'{key}_measured_diagnostic.png',dpi=110);plt.close(fig)
df=pd.DataFrame(events);df.to_csv(OUT/'event_metrics_draft.csv',index=False,encoding='utf-8-sig')
print(df.groupby(['condition','direction'])[['duration_s','signed_peak_Hz','peak_to_peak_Hz','baseline_resid_rms_Hz']].agg(['count','median','min','max']).to_string())
