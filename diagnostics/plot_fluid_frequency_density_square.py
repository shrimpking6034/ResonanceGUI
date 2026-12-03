"""Square-panel frequency-versus-density plots from the current three-fluid fit."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/current_fluid_analysis'
METHOD = 'sweep_plus_ethanol7_pll'

coeff = pd.read_csv(OUT / 'density_coefficients.csv')
points = pd.read_csv(OUT / 'density_points_sensitivity.csv')
coeff = coeff[coeff.method == METHOD].set_index('mode')
points = points[points.method == METHOD]
assert set(coeff.index) == {4, 5, 6, 7}
assert points.groupby('mode').size().eq(3).all()
assert set(points.fluid) == {'ethanol', 'di', 'optiprep'}

plt.rcParams.update({
    'font.family': ['DejaVu Sans', 'Malgun Gothic'],
    'axes.unicode_minus': False,
    'font.size': 11,
    'axes.spines.top': True,
    'axes.spines.right': True,
    'pdf.fonttype': 42,
    'svg.fonttype': 'none',
})
styles = {
    'ethanol': ('Ethanol', '#a268a4', 'o'),
    'di': ('DI water', '#4695b4', 's'),
    'optiprep': ('OptiPrep', '#d78731', '^'),
}
def plot_mode(ax, mode):
    c = coeff.loc[mode]
    group = points[points['mode'] == mode]
    x = np.linspace(760, 1150, 400)
    fit_khz = (c.a_s2 + c.b_s2_per_kg_m3 * x)**(-.5) / 1e3
    ax.plot(x, fit_khz, color='#30343d', lw=1.8,
            label=r'Fit: $1/f^2=a+b\rho$', zorder=2)
    for fluid in ('ethanol', 'di', 'optiprep'):
        p = group[group.fluid == fluid].iloc[0]
        label, color, marker = styles[fluid]
        ax.scatter(p.rho_kg_m3, p.observed_hz / 1e3,
                   color=color, marker=marker, s=82,
                   edgecolors='white', linewidths=.8,
                   label=label, zorder=3)
    # Cross-check the stored R² and fit coordinates before saving.
    predicted = (c.a_s2 + c.b_s2_per_kg_m3 * group.rho_kg_m3.to_numpy())**(-.5)
    np.testing.assert_allclose(predicted, group.predicted_hz.to_numpy(), rtol=1e-11)
    observed = group.observed_hz.to_numpy()
    r2 = 1 - np.sum((observed-predicted)**2)/np.sum((observed-observed.mean())**2)
    np.testing.assert_allclose(r2, c.r2_frequency, atol=1e-12)
    ax.set_title(f'{mode}차  ·  R² = {r2:.5f}', fontweight='semibold', fontsize=13, pad=10)
    ax.set_box_aspect(1)
    ax.set_xlim(755, 1155)
    low = min(np.min(fit_khz), np.min(observed/1e3))
    high = max(np.max(fit_khz), np.max(observed/1e3))
    padding = (high-low)*.09
    ax.set_ylim(low-padding, high+padding)
    ax.set_xticks([800, 900, 1000, 1100])
    ax.grid(color='#dce0e5', linewidth=.75, alpha=.75)
    ax.set_axisbelow(True)
    ax.tick_params(direction='in', top=True, right=True)
    ax.set_xlabel(r'Fluid density, $\rho$ (kg/m³)')
    ax.set_ylabel('Resonance frequency (kHz)')


fig, axes = plt.subplots(2, 2, figsize=(10, 10))
fig.subplots_adjust(left=.095, right=.98, bottom=.14, top=.96,
                    wspace=.25, hspace=.26)
for ax, mode in zip(axes.flat, (4, 5, 6, 7)):
    plot_mode(ax, mode)

handles, labels = axes.flat[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5, .027),
           ncol=4, frameon=False, fontsize=10.5, columnspacing=2.2,
           handlelength=2.3)

stem = OUT / 'fluid_frequency_density_fit_square'
fig.savefig(stem.with_suffix('.png'), dpi=240, facecolor='white')
fig.savefig(stem.with_suffix('.pdf'), facecolor='white')
fig.savefig(stem.with_suffix('.svg'), facecolor='white')
plt.close(fig)

for mode in (4, 5, 6, 7):
    fig = plt.figure(figsize=(7, 7), facecolor='white')
    ax = fig.add_axes([.15, .15, .8, .77])
    plot_mode(ax, mode)
    ax.legend(loc='lower left', frameon=True, fancybox=False,
              facecolor='white', edgecolor='#777c84', framealpha=.96,
              fontsize=10, borderpad=.7, labelspacing=.45)
    single = OUT / f'fluid_frequency_density_mode{mode}_square'
    for suffix in ('.png', '.pdf', '.svg'):
        fig.savefig(single.with_suffix(suffix), dpi=240, facecolor='white')
    plt.close(fig)

print(coeff[['r2_frequency','rmse_hz']].to_string())
print('Saved combined and separate mode 4-7 PNG/PDF/SVG plots in', OUT)
