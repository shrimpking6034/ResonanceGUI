"""Summarize the measured half-power bandwidths and paired chamber peaks."""
from analyze_chamber_sweeps import ROOT, OUT, crossings
import numpy as np
import pandas as pd
from scipy.signal import find_peaks, savgol_filter
import matplotlib.pyplot as plt

results = pd.read_csv(OUT / 'sweep_results.csv')
results['fit_notes'] = results['fit_notes'].fillna('').astype(object)
branches = []
fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
for i, row in results.iterrows():
    d = pd.read_csv(ROOT / '챔버' / row['file'], comment='#')
    f, a = d.Frequency_Hz.to_numpy(), d.Amplitude_R_counts.to_numpy()
    lo, hi, q = crossings(f, a)
    results.loc[i, ['half_power_low_Hz', 'half_power_high_Hz', 'Q_3dB']] = [lo, hi, q]
    results.loc[i, 'Q_3dB_smoothed'] = crossings(f, savgol_filter(a, 7, 2))[2]
    results.loc[i, 'bandwidth_3dB_Hz'] = hi-lo
    if row['mode'] == 2:
        results.loc[i, 'fit_quality_accepted'] = False
        results.loc[i, 'fit_notes'] = '두 피크가 존재하므로 전 구간 단일 공진 피팅 Q는 물리적 Q로 채택하지 않음'
        peaks = find_peaks(savgol_filter(a, 7, 2), prominence=max(a)*.1)[0]
        assert len(peaks) == 2
        for branch, peak in zip(['low_frequency', 'high_frequency'], peaks):
            # Locate the measured maximum in the immediate peak neighborhood.
            start, stop = max(0, peak-3), min(len(a), peak+4)
            peak = start + np.argmax(a[start:stop])
            bl, bh, bq = crossings(f, a, peak)
            note = ''
            if any(bl < f[other] < bh and abs(other-peak) > 3 for other in peaks):
                bq = np.nan
                note = '인접 피크와 -3 dB 구간이 이어져 개별 피크 Q를 산출할 수 없음'
            branches.append(dict(file=row['file'], condition=row['condition'], branch=branch,
                                 nominal_step_Hz=row['nominal_step_Hz'], peak_frequency_Hz=f[peak],
                                 max_amplitude_counts=a[peak], Q_3dB=bq,
                                 bandwidth_Hz=bh-bl if np.isfinite(bq) else np.nan, notes=note))
    if row['mode'] in [2, 3] and row['nominal_step_Hz'] == .5:
        ax, normalized = axes[int(row['mode'])-2]
        label, color = ('상압', '#d97706') if row['condition'] == 'atm' else ('진공', '#2563eb')
        ax.plot(f, a/1e6, color=color, label=label, lw=1.5)
        p = np.argmax(a)
        ax.scatter(f[p], a[p]/1e6, color=color, s=28, zorder=4)
        normalized.plot(f-f[p], a/a[p], color=color, label=label, lw=1.5)
        normalized.plot([lo-f[p], hi-f[p]], [1/np.sqrt(2)]*2, color=color, lw=3)
for mode, (ax, norm) in zip([2, 3], axes):
    ax.set(title=f'{mode}차 구간: 측정 amplitude', xlabel='Frequency (Hz)', ylabel='Amplitude (million FPGA counts)')
    norm.set(title=f'{mode}차 구간: 최대 피크 정렬', xlabel='최대 피크 대비 주파수 (Hz)', ylabel='Amplitude / 최대 amplitude', xlim=(-160,160))
    norm.axhline(1/np.sqrt(2), color='#64748b', ls=':', lw=1)
    for panel in (ax, norm):
        panel.legend()
        panel.grid(alpha=.18)
fig.suptitle('상압·진공 sweep 비교 (파일명 기준 0.5 Hz 데이터)', fontsize=16)
fig.savefig(OUT / 'chamber_comparison.png', dpi=170)
plt.close(fig)
results.to_csv(OUT / 'sweep_results.csv', index=False, encoding='utf-8-sig')
b = pd.DataFrame(branches)
b.to_csv(OUT / 'mode2_peak_results.csv', index=False, encoding='utf-8-sig')

lines = ['# 챔버 상압·진공 sweep 비교', '',
         '원본 CSV 17개를 분석했다. 상압은 1–3차, 진공은 2–7차 데이터가 있다. 공통 비교 구간은 2차·3차이다.', '',
         '## 계산 기준', '',
         '- 최대 amplitude: CSV의 Amplitude_R_counts 원자료 최대값. 단위는 보정 전 FPGA counts이다.',
         '- Q_3dB = 피크 주파수 / (f_high − f_low). 피크 양쪽의 A_peak / √2 교차점을 원자료에서 선형 보간했다.',
         '- 배경 보정 없는 관측 피크의 유효 Q이다. 중첩 피크에서는 개별 고유 모드의 물리적 Q와 다를 수 있다.',
         '- 비교 대표값은 파일명 0.5 Hz sweep이다. 1 Hz sweep은 별도 측정이므로 합치거나 통계 반복 측정으로 취급하지 않았다.',
         '- CSV에는 구동 진폭·검출 gain·실제 압력이 없다. amplitude 배율을 물리적인 응답 증감으로 해석하려면 구동과 gain이 같아야 한다.', '',
         '## 각 sweep의 최대 피크 비교', '',
         '| 구간 | 조건 | 피크 (Hz) | 최대 amplitude (counts) | −3 dB 폭 (Hz) | Q_3dB |',
         '|---|---|---:|---:|---:|---:|']
paired = results[(results.nominal_step_Hz == .5) & results['mode'].isin([2,3])]
for _, r in paired.iterrows():
    lines.append(f"| {r['mode']}차 | {r['condition']} | {r.peak_frequency_Hz:.2f} | {r.max_amplitude_counts:,.0f} | {r.bandwidth_3dB_Hz:.2f} | {r.Q_3dB:.2f} |")
for mode in [2,3]:
    pair = paired[paired['mode'] == mode].set_index('condition')
    ar = pair.loc['vac','max_amplitude_counts']/pair.loc['atm','max_amplitude_counts']
    qr = pair.loc['vac','Q_3dB']/pair.loc['atm','Q_3dB']
    lines += ['', f'{mode}차 구간 최대 피크: 진공/상압 amplitude {ar:.4f}배 ({(ar-1)*100:+.2f}%), Q {qr:.4f}배 ({(qr-1)*100:+.2f}%).']
lines += ['', '## 2차 구간의 두 피크', '',
          '상압에서는 저주파 피크가 가장 크고 진공에서는 고주파 피크가 가장 크다. 따라서 위 최대 피크 비교는 동일 공진 가지 비교로 해석하면 안 된다. 아래는 주파수 순서로 임시 대응한 결과이며 같은 고유 모드라는 확정은 아니다.', '',
          '| 주파수 순서 | 조건 | 피크 (Hz) | 최대 amplitude (counts) | Q_3dB |',
          '|---|---|---:|---:|---:|']
for _, r in b[b.nominal_step_Hz == .5].sort_values(['branch','condition']).iterrows():
    qtext = f'{r.Q_3dB:.2f}' if np.isfinite(r.Q_3dB) else '산출 불가 (인접 피크 중첩)'
    lines.append(f'| {r.branch} | {r.condition} | {r.peak_frequency_Hz:.2f} | {r.max_amplitude_counts:,.0f} | {qtext} |')
lines += ['', '## 추가 확인', '',
          '- 3차 복소 단일 공진 피팅 Q는 상압 약 85.99, 진공 약 105.48로 대역폭 기준과 같은 증가 방향이다.',
          '- 2차 전 구간 단일 공진 피팅은 두 피크를 표현하지 못하므로 Q_fit 값을 채택하지 않았다. CSV에 진단값만 보존했다.',
          '- 1 Hz 데이터의 3차 Q_3dB는 상압 약 78.28, 진공 약 104.22다. 0.5 Hz 데이터와 증가 방향이 같다.',
          '- 4차 파일명은 1 Hz지만 실제 주파수 간격은 약 5.010 Hz다. 모든 계산은 CSV 주파수 열을 사용했다.',
          '- 진공 1차와 상압 4–7차 CSV가 없어 해당 모드의 조건 간 비교는 불가능하다.', '',
          '## 전체 구간의 대표값', '',
          '| 모드 | 조건 | 파일명 간격 (Hz) | 최대 amplitude (counts) | Q_3dB |',
          '|---|---|---:|---:|---:|']
for _, r in results.sort_values('nominal_step_Hz').drop_duplicates(['mode','condition']).sort_values(['mode','condition']).iterrows():
    lines.append(f"| {r['mode']}차 | {r['condition']} | {r.nominal_step_Hz:g} | {r.max_amplitude_counts:,.0f} | {r.Q_3dB:.2f} |")
lines += ['', '## 데이터 출처', ''] + ['- ' + name for name in results.file]
(OUT / 'comparison_report.md').write_text('\n'.join(lines), encoding='utf-8')
print(paired[['mode','condition','max_amplitude_counts','Q_3dB','bandwidth_3dB_Hz']].to_string(index=False))
print(b[b.nominal_step_Hz == .5].to_string(index=False))
