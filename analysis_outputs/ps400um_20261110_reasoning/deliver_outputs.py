"""Export raw-only event figures and clearly labelled analysis tables."""
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

W = Path(__file__).resolve().parent
z = np.load(W / 'new_raw.npz')
t, y = z['t'], z['y']
plt.rcParams.update({'font.size': 12, 'axes.titlesize': 15})
outputs = []
for direction, start, stop in [('rightward', 31.2, 32.6), ('leftward', 68.3, 74.0)]:
    mask = (t > start) & (t < stop)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(t[mask], y[mask], lw=.65, label='Raw frequency')
    ax.set(title=f'Mode 8 - {direction.title()}', xlabel='Time (s)', ylabel='Frequency (Hz)')
    ax.ticklabel_format(useOffset=False, style='plain')
    ax.legend(frameon=False)
    fig.tight_layout()
    for extension in ['png', 'svg']:
        fig.savefig(W / f'{direction}_raw.{extension}', dpi=200)
    plt.close(fig)
    np.savetxt(W / f'{direction}_raw.csv', np.column_stack([t[mask], y[mask]]),
               delimiter=',', header='Time_s,Frequency_Hz', comments='', fmt='%.17g')
    outputs.append({'direction': direction, 'samples': int(mask.sum()),
                    'first_time_s': float(t[mask][0]), 'last_time_s': float(t[mask][-1])})

profiles = json.loads((W / 'peak_profile_initial.json').read_text(encoding='utf-8'))
with (W / 'peak_estimates_ANALYSIS.csv').open('w', newline='', encoding='utf-8-sig') as handle:
    writer = csv.writer(handle)
    writer.writerow(['Direction', 'Peak_order_in_time', 'Estimated_time_s',
                     'Estimated_frequency_Hz', 'Linear_baseline_shift_Hz',
                     'Cubic_baseline_shift_Hz', 'Method'])
    for profile in profiles:
        for p in profile['peaks']:
            writer.writerow([profile['direction'], p['order'], p['time_s'],
                             p['frequency_Hz'], p['linear_baseline_shift_Hz'],
                             p['cubic_baseline_shift_Hz'],
                             '2 ms block means; 5-point quadratic Savitzky-Golay peak locator; external flank baseline'])
(W / 'export_manifest.json').write_text(json.dumps(outputs, indent=2), encoding='utf-8')
print(json.dumps(outputs, indent=2))
