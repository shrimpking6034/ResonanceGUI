from pathlib import Path
import json
import numpy as np
from scipy.signal import savgol_filter
from scipy.ndimage import uniform_filter1d
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=Path(__file__).resolve().parent
for key in ['old8','new8','new10']:
 r=np.load(OUT/f'{key}_2ms.npz');t=r['t'];y=r['y'];dt=.002
 meta=json.loads((OUT/f'{key}_metadata.json').read_text(encoding='utf-8'))
 # Remove slow drift for locating bursts only. All final metrics use local baselines.
 fast=savgol_filter(y,11,2)-savgol_filter(y,251,2)
 energy=np.sqrt(uniform_filter1d(fast**2,101))
 fig,axs=plt.subplots(5,4,figsize=(20,15)); rows=[]
 for i,s in enumerate(meta['segments']):
  ax=axs.flat[i]
  if s['direction']=='unknown':ax.axis('off');continue
  m=(t>s['start_s']+.7)&(t<s['end_s']-.25)
  ix=np.flatnonzero(m)
  if len(ix)==0:continue
  c=ix[np.argmax(energy[ix])];tc=t[c]
  rows.append({'segment':i,'center_s':float(tc),'energy':float(energy[c]),'direction':s['direction']})
  ax.plot(t[m],y[m],lw=.7);ax.axvline(tc,color='red',alpha=.5,lw=.7)
  ax.set_title(f'{i} {s["direction"]} center {tc:.3f}',fontsize=10);ax.ticklabel_format(axis='y',useOffset=True)
 for j in range(len(meta['segments']),20):axs.flat[j].axis('off')
 fig.tight_layout();fig.savefig(OUT/f'{key}_segments.png',dpi=110);plt.close(fig)
 (OUT/f'{key}_candidates.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
 print(key,rows,flush=True)
