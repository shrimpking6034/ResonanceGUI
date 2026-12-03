from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter

OUT=Path(__file__).resolve().parent
fig,axs=plt.subplots(3,1,figsize=(17,11))
for ax,key in zip(axs,['old8','new8','new10']):
    if not (OUT/f'{key}_raw.npz').exists():continue
    r=np.load(OUT/f'{key}_raw.npz'); t=r['t']; y=r['y']
    n=len(t)//25*25
    t=t[:n].reshape(-1,25).mean(axis=1); y=y[:n].reshape(-1,25).mean(axis=1)
    np.savez(OUT/f'{key}_2ms.npz',t=t,y=y)
    meta=json.loads((OUT/f'{key}_metadata.json').read_text(encoding='utf-8'))
    ax.plot(t,y,lw=.6,color='#174b78')
    for s in meta['segments']:
        ax.axvspan(s['start_s'],s['end_s'],color='#f2b35d' if s['direction']=='A_to_B' else '#55adce',alpha=.12)
        ax.axvline(s['start_s'],color='.65',lw=.4)
    ax.set_title(key); ax.set_xlabel('Time (s)'); ax.set_ylabel('Frequency (Hz)'); ax.grid(alpha=.15)
    print(key, 'range',np.quantile(y,[0,.01,.5,.99,1]),flush=True)
fig.tight_layout();fig.savefig(OUT/'overview_diagnostic.png',dpi=130)
