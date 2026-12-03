import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'analysis_outputs' / 'vacuum_atm_1019_1020'
OUT.mkdir(parents=True, exist_ok=True)
# User correction: folder names have the pressure labels reversed.
V = ROOT / '챔버/1020/auto_sweep_20261020_ATM_2'
A = ROOT / '챔버/1019/auto_sweep_20261019_after_code_revision_vacuum'
def load(p):
    with (p / 'summary.csv').open(encoding='utf-8-sig', newline='') as f:
        return {int(r['mode']): r for r in csv.DictReader(f)}
v, a = load(V), load(A)
rows = []
for m in sorted(v.keys() & a.keys()):
    x, y = v[m], a[m]
    fv, fa, qv, qa = map(float, [x['f0_hz'], y['f0_hz'], x['q'], y['q']])
    ok = x['fit_accepted'].lower() == y['fit_accepted'].lower() == 'true'
    rows.append(dict(mode=m, vacuum_f0_hz=fv, atm_f0_hz=fa,
        delta_f_vacuum_minus_atm_hz=fv-fa, delta_f_percent=100*(fv/fa-1),
        vacuum_q=qv, atm_q=qa, q_ratio_vacuum_over_atm=qv/qa,
        vacuum_linewidth_hz=fv/qv, atm_linewidth_hz=fa/qa,
        both_fits_accepted=ok, vacuum_status=x['status'], atm_status=y['status'],
        vacuum_notes=x['notes'], atm_notes=y['notes']))
with (OUT/'comparison.csv').open('w', encoding='utf-8-sig', newline='') as f:
    w=csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

# Retain all source summaries and their provenance without combining unlike runs.
inventory=[]
for day in ('1019','1020'):
    for p in sorted((ROOT/'챔버'/day).rglob('summary.csv')):
        settings=p.with_name('settings.json')
        s=json.loads(settings.read_text(encoding='utf-8-sig')) if settings.exists() else {}
        for r in load(p.parent).values():
            inventory.append(dict(source=str(p.relative_to(ROOT)),
                drive_amplitude_fraction=s.get('parameters',{}).get('drive_amplitude_fraction',''),
                fine_step_hz=s.get('settings',{}).get('fine_step_hz',''), **r))
with (OUT/'source_inventory.csv').open('w',encoding='utf-8-sig',newline='') as f:
    fields=list(dict.fromkeys(k for r in inventory for k in r))
    w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(inventory)

plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False,'font.size':11})
fig, axes=plt.subplots(2,1,figsize=(11,8),sharex=True,layout='constrained')
for ax in axes:
    ax.grid(axis='y',alpha=.25); ax.set_axisbelow(True)
modes=[r['mode'] for r in rows]
axes[0].bar([m-.18 for m in modes],[r['vacuum_q'] for r in rows],.36,label='진공 10/20 (구동 0.3)',color='#2275a5')
axes[0].bar([m+.18 for m in modes],[r['atm_q'] for r in rows],.36,label='상압 10/19 (구동 0.3)',color='#e99c42')
axes[0].set_ylabel('Q'); axes[0].legend(frameon=False)
for r in rows:
    axes[1].bar(r['mode'],r['delta_f_vacuum_minus_atm_hz'],color='#2275a5' if r['both_fits_accepted'] else '#b9bec5')
    if not r['both_fits_accepted']:
        axes[0].axvspan(r['mode']-.45,r['mode']+.45,color='gray',alpha=.12)
        axes[0].text(r['mode'],max(r['vacuum_q'],r['atm_q'])+10,'검토',ha='center',fontsize=9)
axes[1].axhline(0,color='#555',linewidth=.8)
axes[1].set_ylabel('진공 - 상압 공진주파수 (Hz)'); axes[1].set_xlabel('저장된 모드 번호')
axes[1].set_xticks(modes)
fig.suptitle('진공·상압 비교: 동일 스윕 설정 및 구동 진폭\n회색: 한쪽 이상 피팅 미승인 · 모드 번호는 자동 배정 결과',fontsize=14)
fig.savefig(OUT/'comparison.png',dpi=160)
plt.close(fig)

lines=['# 진공·상압 공진 비교','',f'- 진공: `{V.relative_to(ROOT)}`',f'- 상압: `{A.relative_to(ROOT)}`',
    '- 사용자 정정에 따라 폴더명과 반대로 라벨 적용: 10/20 ATM_2는 진공, 10/19 vacuum은 상압. 실제 압력 수치는 저장 JSON에서 찾지 못함.',
    '- 두 측정의 settings 및 parameters 값이 동일함. 구동 진폭 0.3, Fine 간격 2 Hz, 대기 0.1 s, 샘플 512. 시료 재장착·온도·실제 구동 출력의 동일성은 확인되지 않음.',
    '- 저장된 피팅 결과를 비교했으며 재피팅하지 않음. 같은 자동 모드 번호로 대응; 동일 물리 모드 여부는 별도 확인 필요.','',
    '| 모드 | 진공 f0 (Hz) | 상압 f0 (Hz) | 진공-상압 (Hz) | 진공 Q | 상압 Q | Q 비율 | 양쪽 승인 |',
    '|---|---:|---:|---:|---:|---:|---:|---|']
for r in rows:
    lines.append(f"| {r['mode']} | {r['vacuum_f0_hz']:.2f} | {r['atm_f0_hz']:.2f} | {r['delta_f_vacuum_minus_atm_hz']:+.2f} | {r['vacuum_q']:.2f} | {r['atm_q']:.2f} | {r['q_ratio_vacuum_over_atm']:.3f} | {'예' if r['both_fits_accepted'] else '검토 필요'} |")
lines += ['', '## 해석', '',
    '- 양쪽 피팅 승인: 모드 2, 3, 4, 5, 6, 9. 진공 Q/상압 Q는 모드마다 1보다 크거나 작아 일관된 증가가 없음.',
    '- 모드 1: 양쪽 모두 선폭 대비 스윕 해상도 부족. 모드 7: 상압 피팅 범위 부족. 모드 8: 진공 피팅 중심±선폭/2가 측정 범위를 벗어남.',
    '- 다른 ATM 표기 측정(구동 0.2)의 모드 5는 f0=16676.57 또는 17379.35 Hz, Q=84.51 또는 23.20으로 달라짐. 이 보조 측정의 실제 압력 조건은 별도 확인이 필요함. 압력 원인 해석 전 피크 대응과 피팅 안정성 확인이 필요함.',
    '- 이전 Vacuum_5-8 측정은 모드 5가 약 20.28 kHz 등으로 주 비교의 번호와 주파수 대응이 다름. 여러 진공 측정을 모드 번호만으로 평균하지 않았음.',
    '- 이 폴더에는 공진 스윕 자료가 있어 f0와 Q를 비교함. PLL 주파수 잡음·Allan 편차의 압력 비교 결과는 이 자료만으로 산출하지 않음.',
    '- 진폭은 AGC 활성 상태이며 변위 보정 정보가 없어 기계적 변위의 비율로 해석하지 않음.', '', '## 피팅 검토 메모','']
for r in rows:
    if not r['both_fits_accepted']:
        lines += [f"- 모드 {r['mode']} 진공: {r['vacuum_notes']}",f"- 모드 {r['mode']} 상압: {r['atm_notes']}"]
(OUT/'report.md').write_text('\n'.join(lines),encoding='utf-8')
print('\n'.join(lines[8:21]))
print('OUTPUT',OUT)
