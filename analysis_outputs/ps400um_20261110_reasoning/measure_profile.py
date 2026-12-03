from pathlib import Path
import json
import numpy as np
from scipy.signal import savgol_filter,find_peaks
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
W=Path(__file__).resolve().parent
z=np.load(W/'new_raw.npz');tr=z['t'];yr=z['y']
z=np.load(W/'new_2ms.npz');t=z['t'];y=z['y'];ys=savgol_filter(y,5,2)
fig,axs=plt.subplots(1,2,figsize=(15,5))
results=[]
for ax,d,a,b in [(axs[0],'right',31.2,32.6),(axs[1],'left',68.3,74.0)]:
    m=(t>a)&(t<b);ix=np.flatnonzero(m);tx=t[ix];v=ys[ix]
    peaks,prop=find_peaks(v,prominence=.007,distance=15 if d=='right' else 70)
    if len(peaks)>8:peaks=np.sort(peaks[np.argsort(prop['prominences'])[-8:]])
    a0,b0,pre,post=(31.43,32.22,(31.0,31.35),(32.65,33.0)) if d=='right' else (68.9,73.35,(68.3,68.7),(73.65,74.05))
    mid=(a0+b0)/2;flank=((t>pre[0])&(t<pre[1]))|((t>post[0])&(t<post[1]))
    lin=np.polyfit(t[flank]-mid,ys[flank],1);cub=np.polyfit(t[flank]-mid,ys[flank],3)
    records=[]
    for rank,p in enumerate(peaks):records.append(dict(order=rank+1,time_s=float(tx[p]),frequency_Hz=float(v[p]),linear_baseline_shift_Hz=float(v[p]-np.polyval(lin,tx[p]-mid)),cubic_baseline_shift_Hz=float(v[p]-np.polyval(cub,tx[p]-mid))))
    results.append(dict(direction=d,peaks=records,baseline_before_s=pre,baseline_after_s=post))
    raw=(tr>a)&(tr<b);ax.plot(tr[raw],yr[raw],lw=.55,label='Raw frequency')
    ax.set(xlabel='Time (s)',ylabel='Frequency (Hz)',title='Mode 8 - '+('Leftward' if d=='left' else 'Rightward'));ax.ticklabel_format(useOffset=False,style='plain');ax.legend(frameon=False)
fig.tight_layout();fig.savefig(W/'two_passages_raw.png',dpi=180)
(W/'peak_profile_initial.json').write_text(json.dumps(results,indent=2),encoding='utf-8');print(json.dumps(results,indent=2))
