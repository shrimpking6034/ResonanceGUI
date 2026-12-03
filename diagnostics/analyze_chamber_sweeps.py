"""Offline chamber sweep comparison; source files are read only."""
from pathlib import Path
import sys
import re
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from resonance_fit import fit_complex_resonance, assess_fit_quality, model_response

OUT = ROOT / 'outputs' / 'chamber_comparison_20261001'
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family': 'Malgun Gothic', 'axes.unicode_minus': False, 'font.size': 10})

def crossings(f, a, peak_index=None):
    p = int(np.argmax(a)) if peak_index is None else int(peak_index)
    level = a[p] / np.sqrt(2)
    left = np.flatnonzero(a[:p] <= level)
    right = np.flatnonzero(a[p+1:] <= level)
    if not len(left) or not len(right):
        return np.nan, np.nan, np.nan
    i, j = int(left[-1]), int(p+1+right[0])
    lo = f[i] + (level-a[i])*(f[i+1]-f[i])/(a[i+1]-a[i])
    hi = f[j-1] + (level-a[j-1])*(f[j]-f[j-1])/(a[j]-a[j-1])
    return lo, hi, f[p]/(hi-lo)

def main():
    rows, traces = [], {}
    for path in sorted((ROOT / '챔버').glob('*.csv')):
        match = re.search(r'_(atm|vac)_(\d+)\w+_stp_(05|1)hz', path.name, re.I)
        if not match:
            continue
        condition, mode, step = match.groups()
        mode, step = int(mode), (0.5 if step == '05' else 1.0)
        df = pd.read_csv(path, comment='#').sort_values('Frequency_Hz')
        cols = ['Frequency_Hz', 'Amplitude_R_counts', 'X_counts', 'Y_counts']
        assert np.isfinite(df[cols].values).all(), path.name
        f, a, x, y = [df[c].to_numpy() for c in cols]
        assert np.all(np.diff(f) > 0), path.name
        assert np.allclose(a, np.hypot(x, y)), path.name
        p = int(np.argmax(a))
        smooth = savgol_filter(a, 7, 2)
        lo, hi, q3 = crossings(f, a)
        _, _, q_smooth = crossings(f, smooth)
        row = dict(file=path.name, condition=condition, mode=mode, nominal_step_Hz=step,
                   points=len(f), actual_step_Hz=np.median(np.diff(f)), f_min_Hz=f[0], f_max_Hz=f[-1],
                   peak_frequency_Hz=f[p], max_amplitude_counts=a[p],
                   half_power_low_Hz=lo, half_power_high_Hz=hi, Q_3dB=q3,
                   Q_3dB_smoothed=q_smooth)
        fit = fit_complex_resonance(f, x, y, df.X_SEM_counts, df.Y_SEM_counts)
        quality = assess_fit_quality(f, x, y, fit)
        row.update(fit_f0_Hz=fit.f0_hz, Q_fit=fit.q, fit_linewidth_Hz=fit.linewidth_hz,
                   fit_R2=quality.complex_r_squared, fit_quality_accepted=quality.accepted,
                   fit_notes='; '.join(quality.reasons), fit_success=fit.success,
                   resonance_sign=fit.resonance_sign)
        rows.append(row)
        traces[condition, mode, step] = (f, a, smooth, x+1j*y, fit)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    results = pd.DataFrame(rows).sort_values(['mode', 'condition', 'nominal_step_Hz'])
    results.to_csv(OUT / 'sweep_results.csv', index=False, encoding='utf-8-sig')
    fig, axes = plt.subplots(len(rows), 2, figsize=(13, 3*len(rows)), layout='constrained')
    for row, axesrow in zip(rows, axes):
        f, a, smooth, z, fit = traces[row['condition'], row['mode'], row['nominal_step_Hz']]
        prediction = model_response(f, fit.parameters, np.mean(f), fit.resonance_sign)
        ax, phase = axesrow
        ax.plot(f, a, color='#2563eb', lw=.8, label='측정 amplitude')
        ax.plot(f, np.abs(prediction), color='#e85d35', lw=1.5, label='복소 공진 피팅')
        ax.axhline(np.max(smooth)/np.sqrt(2), color='gray', ls=':', label='최대값 / √2')
        ax.set(title=f"{row['condition']} {row['mode']}차 / {row['nominal_step_Hz']} Hz: Qfit={fit.q:.1f}, Q3dB={row['Q_3dB']:.1f}, R²={row['fit_R2']:.3f}", ylabel='Amplitude (counts)', xlabel='Frequency (Hz)')
        ax.legend(fontsize=8)
        phase.plot(f, np.unwrap(np.angle(z))*180/np.pi, lw=.8, label='측정 phase')
        phase.plot(f, np.unwrap(np.angle(prediction))*180/np.pi, lw=1.5, label='피팅 phase')
        phase.set(ylabel='Phase (deg)', xlabel='Frequency (Hz)')
    fig.savefig(OUT / 'all_fit_diagnostics.png', dpi=100)
    plt.close(fig)
    for mode in (2, 3):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout='constrained')
        for condition, label, color in [('atm', '상압', '#d97706'), ('vac', '진공', '#2563eb')]:
            f, a, smooth, z, fit = traces[condition, mode, .5]
            axes[0].plot(f, a, color=color, label=label)
            axes[1].plot(f-f[np.argmax(smooth)], a/np.max(smooth), color=color, label=label)
        axes[0].set(xlabel='Frequency (Hz)', ylabel='Amplitude (FPGA counts)', title=f'{mode}차 모드: 측정 amplitude')
        axes[1].set(xlabel='피크 대비 주파수 (Hz)', ylabel='정규화 amplitude', title='피크 정렬 후 폭 비교')
        axes[1].axhline(1/np.sqrt(2), color='gray', ls=':', label='1/√2')
        for ax in axes:
            ax.legend()
            ax.grid(alpha=.2)
        fig.savefig(OUT / f'mode_{mode}_comparison.png', dpi=170)
        plt.close(fig)

if __name__ == '__main__':
    main()
