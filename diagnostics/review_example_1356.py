"""Reproducible smoothing comparison for the supplied 1356-second recording."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter, butter, sosfiltfilt, welch

ROOT=Path(__file__).resolve().parent
d=pd.read_csv(ROOT/'event_1356_segment.csv')
t=d.Time_s.to_numpy(); y=d.Frequency_Hz.to_numpy()
fs=1/np.median(np.diff(t))
windows=(27,153,305,611)
smooth={n:savgol_filter(y,n,3) for n in windows}
plt.rcParams.update({'font.family':'Arial','font.size':10,'pdf.fonttype':42})
fig,axes=plt.subplots(3,1,figsize=(10,8),layout='constrained')
axes[0].plot(t,y,color='.65',lw=.4,label='Raw')
for n in (153,305,611):axes[0].plot(t,smooth[n],lw=1.2,label=f'SG order 3, {n/fs*1000:.0f} ms ({n} samples)')
axes[0].set(xlim=(1352,1360.9),ylabel='Frequency (Hz)')
axes[0].legend(frameon=False,fontsize=8)
axes[1].plot(t,y,color='.7',lw=.5,label='Raw')
for n in windows:axes[1].plot(t,smooth[n],lw=1,label=f'SG {n/fs*1000:.0f} ms')
zoom=(t>=1355.4)&(t<=1356.8)
axes[1].set(xlim=(1355.4,1356.8),ylim=(y[zoom].min()-.05,y[zoom].max()+.05),ylabel='Frequency (Hz)')
axes[1].legend(frameon=False,fontsize=8)
for col,label in [('PressureCommand_A_V','A'),('PressureCommand_B_V','B')]:
    axes[2].step(t,d[col],where='post',label=label)
axes[2].set(xlim=(1352,1360.9),xlabel='Time (s)',ylabel='Pressure command (V)')
axes[2].legend(frameon=False)
for ax in axes:
    ax.spines[['top','right']].set_visible(False)
    ax.ticklabel_format(useOffset=False,style='plain')
fig.savefig(ROOT/'event_1356_comparison.png',dpi=180)
fig.savefig(ROOT/'event_1356_comparison.pdf')
plt.close(fig)
mask=(t>=1352)&(t<=1354)
noise=sosfiltfilt(butter(2,1,btype='highpass',fs=fs,output='sos'),y[mask])
summary={'sampling_rate_hz':fs,'baseline_interval_s':[1352,1354],
         'raw_highpass_1hz_sigma_hz':float(np.std(noise,ddof=1)),
         'pressure_changes':{c:t[np.flatnonzero(np.diff(d[c].to_numpy())!=0)+1].tolist()
                             for c in ('PressureCommand_A_V','PressureCommand_B_V')}}
print(json.dumps(summary,indent=2))
(ROOT/'event_1356_summary.json').write_text(json.dumps(summary,indent=2))
