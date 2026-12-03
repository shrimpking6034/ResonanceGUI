"""Export the selected 2026-09-21 MIT peak frequency plot as a square figure."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from particle_review_mit_signal import analyze_mit_signal

SOURCE = ROOT / 'Particle_data/raw/raw_20260921_5thmode_SR560.csv'
REVIEW = ROOT / 'Particle_data/processed/20260921/particle_graphs_20260921_FPGA_SR560_5thmode_BW80/retained_review.csv'
OUT = ROOT / 'outputs/particle_drift_20260921'
OUT.mkdir(parents=True, exist_ok=True)

data = pd.read_csv(SOURCE, comment='#', usecols=['Time_s', 'Frequency_Hz'])
events = pd.read_csv(REVIEW).to_dict('records')
analysis = analyze_mit_signal(data, events, sg_order=4, sg_window=27,
                              prominence_sigma=2, antinode_count=5)
event_index = 2
trace = analysis['traces']
trace = trace[trace.event_index == event_index]
antinodes = analysis['antinodes']
antinodes = antinodes[antinodes.event_index == event_index]
assert len(trace) > 50 and len(antinodes) == 5
center = float(analysis['summary'].iloc[event_index-1].time_s)
assert abs(center - 17.728) < .01

plt.rcParams.update({'font.family':['DejaVu Sans','Malgun Gothic'],
                     'font.size':11, 'pdf.fonttype':42, 'svg.fonttype':'none'})
fig = plt.figure(figsize=(7, 7), facecolor='white')
ax = fig.add_axes([.15, .15, .79, .74])
ax.set_box_aspect(1)
ax.plot(trace.time_s, trace.raw_hz, color='#7c858c', lw=.75, label='Raw', zorder=1)
ax.plot(trace.time_s, trace.sg_hz, color='#e07d1c', lw=1.9,
        label='SG (order 4, window 27)', zorder=2)
ax.plot(trace.time_s, trace.baseline_hz, color='#262a2e', lw=1.2,
        ls='--', label='Cubic baseline', zorder=2)
ax.scatter(antinodes.time_s, antinodes.frequency_hz,
           s=44, color='#1768ac', edgecolors='white', linewidths=.7,
           zorder=4, label='5 antinodes')
ax.axvline(center, color='#bc4a4a', lw=1.2, alpha=.85,
           label='Selected event time')
ax.set_xlim(float(trace.time_s.min()), float(trace.time_s.max()))
ax.set_xlabel('Time (s)')
ax.set_ylabel('Frequency (Hz)')
ax.set_title('MIT peak analysis · 5th mode · event #2', fontsize=14,
             fontweight='semibold', pad=12)
ax.ticklabel_format(axis='y', style='plain', useOffset=False)
ax.grid(color='#dce1e6', linewidth=.7, alpha=.75)
ax.set_axisbelow(True)
handles, labels = ax.get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.54, .015),
           ncol=3, fontsize=9, frameon=False, columnspacing=1.5,
           handlelength=2.3)

stem = OUT / 'mit_peak_event02_frequency_square'
for suffix in ('.png', '.pdf', '.svg'):
    fig.savefig(stem.with_suffix(suffix), dpi=230, facecolor='white')
plt.close(fig)
print(f'event time {center:.6f} s, {len(antinodes)} antinodes, {len(trace)} plotted samples')
print(stem)
