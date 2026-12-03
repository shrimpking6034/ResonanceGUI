from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
WORK=Path(__file__).resolve().parent
OUT=WORK.parents[1]/'output/pdf/ps400um_20261106'
df=pd.read_csv(OUT/'event_metrics.csv');summary=pd.read_csv(OUT/'condition_summary.csv')
N={'old8':'기존 관 8차','new8':'신규 관 8차','new10':'신규 관 10차'}
D={'left':'왼쪽','right':'오른쪽'}
checks=[]
for key in N:
 raw=np.load(WORK/f'{key}_raw.npz');t=raw['t'];y=raw['y']
 for _,r in df[(df.condition==key)&df.representative].iterrows():
  use=(t>r.seed_start_s-.9)&(t<r.seed_end_s+1)
  tx=t[use];z=savgol_filter(y[use],125,2)
  flank=((tx>r.flank_pre_start_s)&(tx<r.flank_pre_end_s))|((tx>r.flank_post_start_s)&(tx<r.flank_post_end_s))
  mid=(r.seed_start_s+r.seed_end_s)/2
  coef=np.polyfit(tx[flank]-mid,z[flank],1)
  delta=z-np.polyval(coef,tx-mid)
  event=(tx>r.boundary_search_start_s)&(tx<r.boundary_search_end_s)
  sign=-1 if key=='new10' else 1
  amp=sign*np.max(sign*delta[event]);active=tx[event&(sign*delta>=abs(amp)*.1)]
  duration=active[-1]-active[0]
  check={'condition':key,'direction':r.direction,'raw10ms_signed_peak_Hz':float(amp),'raw10ms_duration_s':float(duration),'peak_difference_Hz':float(amp-r.signed_peak_Hz),'duration_difference_s':float(duration-r.duration_s)}
  checks.append(check)
  assert abs(check['peak_difference_Hz'])<.01,check
  assert abs(check['duration_difference_s'])<.025,check
pd.DataFrame(checks).to_csv(WORK/'raw_crosscheck.csv',index=False,encoding='utf-8-sig')
print('Raw-data crosscheck:',checks)

lines=['# PS 400 µm 통과 신호 비교','',
 '측정일: 2026-11-06. A 압력이 높으면 오른쪽(A→B), B 압력이 높으면 왼쪽(B→A)이라는 사용자 확인을 반영했습니다.',
 '', '## 주요 결과','',
 '8차 모드에서는 기존 관과 신규 관 모두 주파수 상승이 반복됩니다. 신규 관의 10차 모드에서는 두 방향 모두 주파수 하강이 관측됩니다.',
 '관 교체 후에도 상승이 유지되므로 기존 관의 변형만으로 상승을 설명하기는 어렵습니다. 다만 관의 실제 변형 상태나 응답 부호의 물리적 원인을 이 자료만으로 확정하지는 않습니다.',
 '', '| 조건 | 방향 | 통과 수 | T 중앙값 (s) | T 25–75% (s) | Δf 중앙값 (Hz) | Δf/f0 중앙값 (ppm) | 피크-투-피크 중앙값 (Hz) |',
 '|---|---|---:|---:|---|---:|---:|---:|']
for k in N:
 for d in D:
  r=summary[(summary.condition==k)&(summary.direction==d)].iloc[0]
  lines.append(f'| {N[k]} | {D[d]} | {int(r.n_passages)} | {r.duration_s_median:.3f} | {r.duration_s_q25:.4f}–{r.duration_s_q75:.4f} | {r.signed_peak_Hz_median:+.3f} | {r.signed_peak_ppm_median:+.2f} | {r.peak_to_peak_Hz_median:.3f} |')
def s(k,d,col):return float(summary[(summary.condition==k)&(summary.direction==d)].iloc[0][col+'_median'])
lines+=['', '### 8차 모드의 좌우 통과 시간','',
 f'- 기존 관: 왼쪽 {s("old8","left","duration_s"):.3f} s, 오른쪽 {s("old8","right","duration_s"):.3f} s. 왼쪽이 {s("old8","left","duration_s")/s("old8","right","duration_s"):.2f}배 길었습니다.',
 f'- 신규 관: 왼쪽 {s("new8","left","duration_s"):.3f} s, 오른쪽 {s("new8","right","duration_s"):.3f} s. 왼쪽이 {s("new8","left","duration_s")/s("new8","right","duration_s"):.2f}배 길었습니다.',
 f'- 관 교체 후 왼쪽 T 중앙값은 {(s("new8","left","duration_s")/s("old8","left","duration_s")-1)*100:.1f}% 늘고, 오른쪽은 {(1-s("new8","right","duration_s")/s("old8","right","duration_s"))*100:.1f}% 줄었습니다.',
 '', '### 주파수 변화','',
 f'- 관 교체 후 8차의 상승 폭 중앙값은 왼쪽 {(1-s("new8","left","signed_peak_Hz")/s("old8","left","signed_peak_Hz"))*100:.1f}%, 오른쪽 {(1-s("new8","right","signed_peak_Hz")/s("old8","right","signed_peak_Hz"))*100:.1f}% 작아졌습니다.',
 f'- 신규 관에서 10차/8차의 |Δf| 중앙값 비는 왼쪽 {abs(s("new10","left","signed_peak_Hz")/s("new8","left","signed_peak_Hz")):.2f}, 오른쪽 {abs(s("new10","right","signed_peak_Hz")/s("new8","right","signed_peak_Hz")):.2f}입니다.',
 f'- 기준 주파수가 약 48.65 kHz와 77.96 kHz로 다릅니다. |Δf/f0|의 중앙값 비는 왼쪽 {abs(s("new10","left","signed_peak_ppm")/s("new8","left","signed_peak_ppm")):.2f}, 오른쪽 {abs(s("new10","right","signed_peak_ppm")/s("new8","right","signed_peak_ppm")):.2f}입니다.',
 '', '## 통과 시간의 정의와 민감도','',
 'T는 국소 기준선을 뺀 주파수 응답이 해당 사건의 주 피크 진폭 10%를 처음·마지막으로 넘는 시각 사이의 폭입니다. 8차는 양의 응답, 10차는 음의 응답을 사용합니다. 중간의 여러 봉우리 사이에서 임계값 아래로 내려가더라도 한 통과로 묶었습니다. 전체 관 이동 시간이나 영상으로 검증된 입자 체류 시간은 아닙니다.',
 '아래는 같은 사건과 기준선을 유지하고 임계값만 5%, 10%, 20%로 바꾼 T 중앙값입니다. 2 ms 간격에서 계산했으며, 수치의 소수점 자릿수가 물리적 측정 정확도를 뜻하지는 않습니다.',
 '', '| 조건 | 방향 | T 5% (s) | T 10% (s) | T 20% (s) |', '|---|---|---:|---:|---:|']
for k in N:
 for d in D:
  r=summary[(summary.condition==k)&(summary.direction==d)].iloc[0]
  lines.append(f'| {N[k]} | {D[d]} | {r.duration_05pct_s_median:.3f} | {r.duration_s_median:.3f} | {r.duration_20pct_s_median:.3f} |')
lines+=['', '## 처리 및 대표 통과 선택','',
 '1. CSV 원본의 시간, 주파수, 유동 방향, 압력 명령과 압력 실측 열을 추출했습니다. 원본 파일은 수정하지 않았습니다.',
 '2. 25개 원자료를 평균하여 2 ms 시계열을 만들고 5점·2차 Savitzky–Golay 필터를 적용했습니다. 원자료는 12,500 Hz입니다.',
 '3. 방향 전환 후 0.7 s와 다음 전환 직전 0.25 s를 피한 영역에서 고주파 변동 에너지로 후보를 찾았습니다. 후보 검출용 신호는 22 ms와 502 ms 평활값의 차이의 202 ms RMS입니다. 이 신호는 최종 Δf 계산에 쓰지 않았습니다.',
 '4. 8차에서는 각 후보 부근의 8개 주요 양의 봉우리를 찾아 양끝 반주기를 포함한 초기 경계를 잡았습니다. 봉우리 prominence는 0.10 Hz 이상, 반높이 폭은 왼쪽 0.40 s 이하/오른쪽 0.15 s 이하입니다. 느린 압력·드리프트 변화를 입자 봉우리로 세지 않기 위한 조건입니다. 10차에서는 주파수 하강의 최대 기울기와 뒤따르는 회복의 최대 기울기를 초기 경계로 삼았습니다.',
 '5. 8차 기준선은 초기 진입 전 0.45–0.10 s, 초기 이탈 후 0.10–0.45 s 구간의 최소제곱 직선입니다. 10차는 진입 전 0.60–0.20 s, 회복 기울기 최대점 후 0.30–0.70 s로 회복 꼬리를 피했습니다. 사건별 정확한 적합 구간과 기울기는 event_metrics.csv에 있습니다.',
 '6. 초기 경계 주변에서 10% 교차의 첫·마지막 시각을 찾았습니다. 8차는 양끝 0.15 s 확장, 10차는 앞 0.15 s/뒤 0.60 s 확장입니다. 모든 최종 경계가 검색 범위 안에 있어 검색 경계에 잘린 사건은 없습니다. 국소 선형 기준선 선택은 특히 10차의 넓은 dip 크기에 일부 영향을 줄 수 있습니다.',
 '7. Δf는 8차에서 max(f−baseline), 10차에서 min(f−baseline)입니다. 피크-투-피크는 같은 검색 구간의 max(f−baseline)−min(f−baseline)입니다. ppm은 사건별 Δf를 해당 국소 기준 주파수로 나눈 값입니다.',
 '8. 각 조건·방향의 T와 Δf에 대해 중앙값과 IQR을 구했습니다. 대표 통과는 ((T−중앙값)/IQR)^2 + ((Δf−중앙값)/IQR)^2가 가장 작은 실제 사건입니다. 평균 파형이나 합성 파형이 아닙니다.',
 '9. 모든 사건의 기준선 보정 파형과 경계를 시각적으로 확인했습니다. 대표 6개는 12,500 Hz 원자료에 별도 125점 평활·기준선 적합을 해 대조했습니다.',
 f'   원자료 대조의 최대 Δf 차이 {max(abs(r["peak_difference_Hz"]) for r in checks):.4f} Hz, 최대 T 차이 {max(abs(r["duration_difference_s"]) for r in checks):.4f} s였습니다.',
 '', '## 포함·제외와 해석 범위','',
 '- 완전한 파형 46회: 기존 8차 왼쪽 6/오른쪽 7, 신규 8차 왼쪽 8/오른쪽 8, 신규 10차 왼쪽 8/오른쪽 9.',
 '- 두 8차 파일의 시작 시 왼쪽 유동 구간에는 명확한 입자 봉우리 묶음이 없어 포함하지 않았습니다. 방향이 unknown인 정지 구간은 제외했습니다. 10차의 17개 방향 구간은 각각 완전한 1회 통과를 포함했습니다.',
 '- n은 통과 횟수이며 독립 입자 수가 아닙니다. 동일 입자의 왕복인지 여러 입자인지 식별할 정보가 없어 독립 표본으로 가정하거나 유의성 검정을 하지 않았습니다.',
 '- 방향마다 압력 명령 차이는 같습니다(8차 |A−B|=0.04 V). 그러나 명령 전압의 대칭이 실제 차압이나 유속의 대칭을 보장하지 않습니다. 기존 관은 실측 압력이 없고 신규 8차는 후반에만 있습니다.',
 '- 10차의 오른쪽 압력 명령 차이는 0.02 V로 8차의 0.04 V와 다릅니다. 양 방향 및 모드 간 통과 시간 차이를 모드만의 효과로 해석할 수 없습니다. 부호 반전은 직접 관측된 비교 결과입니다.',
 '- 관 교체 전후 기준 주파수, 설치 상태, PLL 적분 이득과 지연 보정값이 달라집니다. 공통 UI 대역폭 80 Hz가 실제 폐루프 응답 일치를 입증하지는 않습니다.',
 '- 소프트웨어 시각은 호스트 재구성 값이며 하드웨어 타임스탬프가 없습니다. 주파수 결측/역전 시간/중복 시간은 없지만, 외부 영상과 동기화되지는 않았습니다.',
 '- 입자 정보는 사용자 설명의 PS 400 µm를 따랐습니다. 원본 메타데이터의 Particle_material=SS, 크기=130–155 µm는 불일치 상태로 기록하고 덮어쓰지 않았습니다.',
 '', '## 원본 파일','']
for k in N:
 meta=json.loads((WORK/f'{k}_metadata.json').read_text(encoding='utf-8'))
 lines.append(f'- {N[k]}: `{meta["file"]}` — {meta["n"]:,}점, {meta["duration_s"]:.5f} s')
lines+=['','## 결과 파일','',
 '- PS400um_comparison_posters.pdf: 4페이지. 금속관 비교, 모드 비교, 정량 분포, 분석 기준.',
 '- 01_tube_comparison.png / .svg: 기존·신규 관의 8차 대표 파형.',
 '- 02_mode_comparison.png / .svg: 신규 관의 8차·10차 대표 파형.',
 '- 03_quantitative_comparison.png: 전체 통과 분포와 요약 표.',
 '- event_metrics.csv: 46개 사건별 지표·원본 시간·기준선 구간·대표 선택 여부.',
 '- condition_summary.csv: 조건·방향 6그룹의 중앙값·사분위·범위·대표 원본 시간.',
 '- analysis_notes.md: 본 분석 설명.']
(OUT/'analysis_notes.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print('Sensitivity:',summary[['condition','direction','duration_05pct_s_median','duration_s_median','duration_20pct_s_median']].to_string(index=False))
