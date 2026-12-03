from pathlib import Path
import json
import numpy as np
from scipy.signal import savgol_filter
from scipy.ndimage import uniform_filter1d
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
W=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'path.simplify':False,'agg.path.chunksize':25000})
z=np.load(W/'new_raw.npz');tr=z['t'];yr=z['y'];n=len(tr)//25*25
t=tr[:n].reshape(-1,25).mean(1);y=yr[:n].reshape(-1,25).mean(1)
np.savez(W/'new_2ms.npz',t=t,y=y)
meta=json.loads((W/'new_metadata.json').read_text(encoding='utf-8'))
fast=savgol_filter(y,11,2)-savgol_filter(y,251,2);energy=np.sqrt(uniform_filter1d(fast**2,101))
fig,ax=plt.subplots(figsize=(13,4));ax.plot(tr,yr,lw=.5,label='Raw frequency');ax.set(xlabel='Time (s)',ylabel='Frequency (Hz)',title='New tube, mode 8 - Full recording');ax.ticklabel_format(useOffset=False,style='plain');ax.legend(frameon=False);fig.tight_layout();fig.savefig(W/'new_full_raw.png',dpi=180);plt.close(fig)
fig,axs=plt.subplots(4,3,figsize=(17,13));candidates=[]
for i,s in enumerate(meta['segments']):
    ax=axs.flat[i]
    if s['direction'] not in ['A_to_B','B_to_A']:ax.axis('off');continue
    m=(t>s['start_s']+.5)&(t<s['end_s']-.2)
    ix=np.flatnonzero(m)
    c=ix[np.argmax(energy[ix])]
    candidates.append(dict(segment=s['segment'],direction=s['direction'],center_s=float(t[c]),energy=float(energy[c])))
    r=(tr>s['start_s'])&(tr<s['end_s']);ax.plot(tr[r],yr[r],lw=.5);ax.set_title(f'{s["segment"]}: {s["direction"]}');ax.set_xlabel('Time (s)');ax.set_ylabel('Frequency (Hz)');ax.ticklabel_format(useOffset=False,style='plain')
for j in range(len(meta['segments']),12):axs.flat[j].axis('off')
fig.tight_layout();fig.savefig(W/'segment_raw_diagnostic.png',dpi=120)
(W/'candidates.json').write_text(json.dumps(candidates,indent=2),encoding='utf-8');print(candidates)
