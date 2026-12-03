"""Poster plot of pressure-matched round-trip density estimates."""
import csv
import math
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SOURCE = ROOT / 'Particle_data/raw/raw_20260921_5thmode_SR560_2_review.csv'
SENSITIVITY = 22180055.174  # pg/Hz
DIAMETER = 205e-6  # m
FLUID_DENSITY = 997.0  # kg/m3
REFERENCE = 7930.0  # kg/m3
parser = argparse.ArgumentParser()
parser.add_argument('--exclude-pair', type=int)
args = parser.parse_args()

with SOURCE.open(encoding='utf-8-sig', newline='') as handle:
    events = list(csv.DictReader(handle))
# The first two events have no retained reverse passage. Pressure history
# confirms that events 3/4 through 17/18 form eight forward/reverse pairs.
densities = []
for index in range(2, len(events), 2):
    depth = sum(float(row['depth_hz']) for row in events[index:index+2]) / 2
    mass_kg = SENSITIVITY * depth * 1e-15
    densities.append(FLUID_DENSITY + mass_kg / (math.pi / 6 * DIAMETER**3))
x = list(range(1, len(densities) + 1))
if args.exclude_pair is not None:
    retained = [(pair, density) for pair, density in zip(x, densities)
                if pair != args.exclude_pair]
    x, densities = map(list, zip(*retained))
mean = sum(densities) / len(densities)

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 17,
    'axes.labelsize': 21, 'axes.linewidth': 1.2,
    'xtick.labelsize': 18, 'ytick.labelsize': 17,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
    'savefig.facecolor': 'white',
})
fig, ax = plt.subplots(figsize=(16, 4.6))
fig.subplots_adjust(left=.095, right=.985, bottom=.22, top=.78)
ax.axhline(REFERENCE, color='#D55E00', linewidth=2, linestyle=(0, (6, 4)),
           label=r'SS reference: 7,930 kg/m$^3$', zorder=2)
ax.plot(x, densities, color='#0072B2', marker='o', markersize=10,
        markeredgecolor='white', markeredgewidth=1.4, linewidth=1.6,
        zorder=3)
for pos, value in zip(x, densities):
    ax.annotate(f'{value:,.0f}', (pos, value),
                xytext=(0, 13 if value >= REFERENCE else -17),
                va='bottom' if value >= REFERENCE else 'top',
                textcoords='offset points', ha='center', fontsize=17,
                color='#005C8E')
ax.set(xlabel='Round-trip pair', ylabel=r'Density (kg/m$^3$)',
       xlim=(.55, 8.45), ylim=(7200, 8950))
ax.set_xticks(x)
ax.set_yticks([7500, 8000, 8500])
ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
ax.grid(axis='y', color='#E6E9ED', linewidth=.8, zorder=0)
ax.spines[['top', 'right']].set_visible(False)
ax.tick_params(direction='out', length=5, pad=8)
ax.legend(loc='upper right', frameon=False, fontsize=16)
fig.text(.095, .92, 'Particle density by round-trip pair',
         fontsize=25, weight='bold', ha='left')
fig.text(.985, .92, f'Mean: {mean:,.0f} kg/m³  ({(mean/REFERENCE-1)*100:+.2f}%)',
         fontsize=19, ha='right', color='#333333')
fig.text(.095, .825, r'$d = 205\ \mu$m', fontsize=18, color='#555555')
for extension in ('png', 'svg', 'pdf'):
    suffix = f'_exclude_pair{args.exclude_pair}' if args.exclude_pair is not None else ''
    fig.savefig(OUT / f'round_trip_density_poster{suffix}.{extension}', dpi=300)
plt.close(fig)
print(f'Mean density: {mean:.6f} kg/m3')
