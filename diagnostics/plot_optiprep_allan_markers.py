"""Plot the existing raw OptiPrep Allan deviations with a marker at every tau."""
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'outputs/current_fluid_analysis/allan_all_methods.csv'
SETTINGS = ROOT / 'outputs/current_fluid_analysis/settings.json'
OUT = ROOT / 'outputs/current_fluid_analysis'

data = pd.read_csv(SOURCE)
settings = json.loads(SETTINGS.read_text(encoding='utf-8'))
plot_data = data[(data['fluid'] == 'optiprep') & (data['method'] == 'raw')].copy()
assert set(plot_data['mode']) == {4, 5, 6, 7}
assert plot_data.groupby('mode').size().eq(53).all()
assert np.isfinite(plot_data[['tau_s', 'adev_hz']].to_numpy()).all()
assert (plot_data[['tau_s', 'adev_hz']] > 0).all().all()
for _, group in plot_data.groupby('mode'):
    assert group['tau_s'].is_monotonic_increasing

colors = {4: '#30343d', 5: '#65abc3', 6: '#7777b0', 7: '#ac5994'}
markers = {4: 'o', 5: 's', 6: 'D', 7: '^'}

plt.rcParams.update({
    'font.family': ['DejaVu Sans', 'Malgun Gothic'],
    'font.size': 12,
    'axes.spines.top': True,
    'axes.spines.right': True,
    'axes.linewidth': 1.1,
    'pdf.fonttype': 42,
    'svg.fonttype': 'none',
})

fig = plt.figure(figsize=(7.7, 8.1), facecolor='white')
ax = fig.add_axes([.18, .17, .75, .71])
ax.set_box_aspect(1)
for mode in (4, 5, 6, 7):
    group = plot_data[plot_data['mode'] == mode].sort_values('tau_s')
    ax.plot(group['tau_s'], group['adev_hz'],
            color=colors[mode], lw=1.7,
            marker=markers[mode], markersize=4.7,
            markerfacecolor=colors[mode], markeredgecolor='white', markeredgewidth=.35,
            markevery=1, label=f'Mode {mode}', zorder=mode)

ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlim(2.7e-4, 20)
ax.set_ylim(6e-3, .8)
ax.set_xlabel(r'Averaging time, $\tau$ (s)', fontsize=13, labelpad=7)
ax.set_ylabel('Allan deviation (Hz)', fontsize=13, labelpad=7)
ax.xaxis.set_major_locator(LogLocator(base=10))
ax.yaxis.set_major_locator(LogLocator(base=10))
ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
ax.xaxis.set_minor_formatter(NullFormatter())
ax.yaxis.set_minor_formatter(NullFormatter())
ax.tick_params(which='both', direction='in', top=True, right=True)
ax.tick_params(which='major', length=6, width=1, labelsize=11)
ax.tick_params(which='minor', length=3, width=.8)
ax.grid(which='major', color='#d9dce2', lw=.7, alpha=.7)
ax.legend(loc='lower right', title='Resonant mode', fontsize=10.5,
          title_fontsize=10.5, frameon=True, fancybox=False,
          facecolor='white', edgecolor='#50545a', framealpha=.96,
          handlelength=1.8, borderpad=.7, labelspacing=.45)

fig.text(.18, .955, 'OptiPrep | Frequency stability by mode', fontsize=16,
         fontweight='semibold', ha='left', va='top')
fig.text(.18, .92, 'Raw FPGA PLL frequency · overlapping Allan deviation',
         fontsize=10.5, color='#505b6a', ha='left', va='top')
fig.text(.18, .075,
         f"Shared analysis interval: {settings['interval_s'][0]:g}–{settings['interval_s'][1]:g} s  ·  Each marker is one calculated τ point",
         fontsize=9.3, color='#5e6875', ha='left', va='bottom')

stem = OUT / 'allan_optiprep_raw_markers_square'
fig.savefig(stem.with_suffix('.png'), dpi=250, facecolor='white')
fig.savefig(stem.with_suffix('.pdf'), facecolor='white')
fig.savefig(stem.with_suffix('.svg'), facecolor='white')
plt.close(fig)
print(f'{len(plot_data)} plotted values, {len(plot_data)//4} markers per mode')
print(plot_data.groupby('mode').agg(min_tau_s=('tau_s', 'min'),
    max_tau_s=('tau_s', 'max'), min_adev_hz=('adev_hz', 'min'),
    max_adev_hz=('adev_hz', 'max')).to_string())
print(stem)
