"""Square comparison of the raw and raw-minus-SG OptiPrep seventh mode."""
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import numpy as np
import pandas as pd
from scipy.signal import savgol_coeffs, fftconvolve

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/current_fluid_analysis'
STEM = 'raw_20260923_optiprep_7th_100'
raw_file = ROOT / '기본연구' / f'{STEM}.csv'
cache_file = OUT / 'cache' / f'{STEM}.npz'
identity = json.loads((OUT / 'cache' / f'{STEM}.json').read_text(encoding='utf-8'))['identity']
assert [raw_file.stat().st_size, raw_file.stat().st_mtime_ns] == identity
settings = json.loads((OUT / 'settings.json').read_text(encoding='utf-8'))
start, end = settings['interval_s']
with np.load(cache_file) as data:
    t, f = data['t'], data['f']

fs = 1 / np.median(np.diff(t))
window = max(5, int(round(fs)) | 1)
context = (t >= start - 1) & (t <= end + 1)
tt, ff = t[context], f[context]
centered = ff - np.median(ff)
sg = fftconvolve(centered, savgol_coeffs(window, 2), mode='same')
residual = centered - sg
sg += np.median(ff)
show = (tt >= start) & (tt <= end)
tt, ff, sg, residual = (v[show] for v in (tt, ff, sg, residual))

metrics = pd.read_csv(OUT / 'noise_all_methods.csv')
metrics = metrics[(metrics.fluid == 'optiprep') & (metrics['mode'] == 7)].set_index('method')
raw_sd, res_sd = float(np.std(ff)), float(np.std(residual))
np.testing.assert_allclose(raw_sd, metrics.loc['raw', 'std_hz'], atol=1e-9)
np.testing.assert_allclose(res_sd, metrics.loc['sg_baseline_1s', 'std_hz'], atol=1e-9)

def extrema_line(time, signal, samples_per_bin=160):
    """Retain each display bin's extrema while keeping PDF/SVG compact."""
    n = len(time) // samples_per_bin
    out = []
    for k in range(n):
        ids = np.arange(k*samples_per_bin, (k+1)*samples_per_bin)
        out.extend([ids[np.argmin(signal[ids])], ids[np.argmax(signal[ids])]])
    out.extend(range(n*samples_per_bin, len(time)))
    ids = np.unique(out)
    return time[ids], signal[ids]

plt.rcParams.update({'font.family':['DejaVu Sans','Malgun Gothic'],
                     'font.size':11, 'axes.unicode_minus':False,
                     'pdf.fonttype':42, 'svg.fonttype':'none'})
fig, axes = plt.subplots(2, 1, figsize=(8, 8), sharex=True,
                         gridspec_kw={'height_ratios':[1, 1]})
fig.subplots_adjust(left=.14, right=.96, top=.85, bottom=.115, hspace=.30)

x, y = extrema_line(tt, ff)
axes[0].plot(x, y, color='#69788d', lw=.5, label='Raw', rasterized=True)
stride = max(1, len(tt)//6000)
axes[0].plot(tt[::stride], sg[::stride], color='#e18b29', lw=1.7,
             label='1 s SG baseline')
axes[0].set_ylabel('Frequency (Hz)')
axes[0].set_title(f'Raw   ·   σ = {raw_sd:.3f} Hz', loc='left', fontsize=14,
                  fontweight='semibold', pad=7)
axes[0].legend(loc='upper right', frameon=False, ncol=2, fontsize=9)
axes[0].yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
axes[0].ticklabel_format(axis='y', style='plain', useOffset=False)

bin_size = max(1, round(.25 * fs))
n = len(residual) // bin_size
bt = tt[:n*bin_size].reshape(n, bin_size).mean(axis=1)
br = residual[:n*bin_size].reshape(n, bin_size)
low_q, median_q, high_q = np.quantile(br, [.1, .5, .9], axis=1)
axes[1].fill_between(bt, low_q, high_q, color='#128388', alpha=.28,
                     label='10–90% within each 0.25 s')
axes[1].plot(bt, median_q, color='#128388', lw=.8)
axes[1].axhline(0, color='#667382', lw=.9)
axes[1].axhline(res_sd, color='#c45b62', ls='--', lw=1,
                label='±1σ')
axes[1].axhline(-res_sd, color='#c45b62', ls='--', lw=1)
axes[1].set_ylabel('Raw − SG (Hz)')
axes[1].set_xlabel('Measurement time (s)')
axes[1].set_title(f'Raw − 1 s SG baseline   ·   σ = {res_sd:.4f} Hz',
                  loc='left', fontsize=14, fontweight='semibold', pad=7)
axes[1].legend(loc='upper right', frameon=False, fontsize=8, ncol=2)
for ax in axes:
    ax.set_xlim(start, end)
    ax.grid(color='#dce1e6', alpha=.55, linewidth=.7)
    ax.set_axisbelow(True)
    ax.spines[['top','right']].set_visible(False)

fig.text(.14, .975, 'OptiPrep · 7th resonant mode', fontsize=16,
         fontweight='semibold', ha='left', va='top')
fig.text(.14, .048,
         f'Same {start:g}–{end:g} s interval · σ from all samples · '
         'residual band: 0.25 s bins',
         fontsize=9, color='#5d6a77')

stem = OUT / 'optiprep_7th_raw_vs_raw_minus_sg_square'
fig.savefig(stem.with_suffix('.png'), dpi=230, facecolor='white')
fig.savefig(stem.with_suffix('.pdf'), facecolor='white')
fig.savefig(stem.with_suffix('.svg'), facecolor='white')
plt.close(fig)
print(f'Raw sigma: {raw_sd:.6f} Hz; raw-SG sigma: {res_sd:.6f} Hz; points: {len(tt)}')
print(stem)
