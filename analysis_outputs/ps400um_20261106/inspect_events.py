from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter,find_peaks
OUT=Path(__file__).resolve().parent
fig,axs=plt.subplots(3,2,figsize=(16,11))
intervals={'old8':[(37,42),(17,20)],'new8':[(66,71),(53,55.5)],'new10':[(42,45.5),(16,19)]}
for i,key in enumerate(intervals):
 r=np.load(OUT/f'{key}_2ms.npz');t=r['t'];y=r['y']
 for j,(a,b) in enumerate(intervals[key]):
  m=(t>a)&(t<b);ax=axs[i,j];ax.plot(t[m],y[m],lw=.8);ax.set_title(f'{key}: '+('Left' if j==0 else 'Right'));ax.ticklabel_format(axis='y',useOffset=False);ax.grid(alpha=.15)
fig.tight_layout();fig.savefig(OUT/'events_diagnostic.png',dpi=130)
