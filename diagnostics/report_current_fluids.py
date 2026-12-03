"""Assemble auditable tables and a browser-readable scientific report."""
from pathlib import Path
import json,html
import numpy as np
import pandas as pd
from scipy.signal import welch,find_peaks
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/current_fluid_analysis'
setting=json.loads((OUT/'settings.json').read_text());missing=json.loads((OUT/'missing_inputs.json').read_text())
noise=pd.read_csv(OUT/'noise_all_methods.csv');adev=pd.read_csv(OUT/'allan_all_methods.csv')
pulse=pd.read_csv(OUT/'pulse_recovery_and_thresholds.csv');resolution=pd.read_csv(OUT/'resolution_summary.csv')
coeff=pd.read_csv(OUT/'density_coefficients.csv');points=pd.read_csv(OUT/'density_points_sensitivity.csv')
full=pd.read_csv(OUT/'full_record_stats.csv');manifest=pd.read_csv(OUT/'input_manifest.csv')
spectra=[]
for r in full.itertuples():
    p=OUT/'cache'/(Path(r.source).stem+'.npz')
    with np.load(p) as data:
        t=data['t'];f=data['f'];sel=(t>=setting['interval_s'][0])&(t<=setting['interval_s'][1]);x=f[sel]
    freq,power=welch(x-x.mean(),r.fs_from_time_hz,nperseg=round(8*r.fs_from_time_hz),detrend='linear')
    ix=find_peaks(power)[0];ix=[i for i in ix if .5<=freq[i]<=500]
    top=sorted(ix,key=lambda i:power[i],reverse=True)[:3]
    row=dict(fluid=r.fluid,mode=r.mode)
    for j,i in enumerate(top): row[f'peak{j+1}_hz']=freq[i];row[f'peak{j+1}_asd_hz_sqrt_hz']=np.sqrt(power[i])
    for lo,hi in [(0,1),(1,10),(10,100),(100,r.fs_from_time_hz/2)]:
        mask=(freq>=lo)&(freq<hi);row[f'rms_{lo:g}_{hi:g}_hz']=np.sqrt(np.trapezoid(power[mask],freq[mask]))
    spectra.append(row)
spectra=pd.DataFrame(spectra);spectra.to_csv(OUT/'spectral_noise.csv',index=False)

# Keep a compact summary with units and both full/common-interval statistics.
piv=noise.pivot(index=['fluid','mode'],columns='method',values='std_hz')
piv.to_csv(OUT/'noise_comparison_matrix_hz.csv')
gain=pulse.groupby(['method','fwhm_s']).agg(gain_min=('gain_min','min'),gain_max=('gain_max','max')).reset_index()
gain['minimum_amplitude_retained_percent']=100*gain.gain_min
gain.to_csv(OUT/'signal_retention_summary.csv',index=False)
best_pulse=pulse[pulse.gain_min>=.9].sort_values('apparent_density_input_3sigma_kg_m3').groupby(['fluid','mode','fwhm_s'],as_index=False).first()
best_pulse.to_csv(OUT/'pulse_threshold_preserving_90percent.csv',index=False)
primary=points[points.method=='sweep_plus_ethanol7_pll']
freqtable=primary.pivot(index='mode',columns='fluid',values='observed_hz')
sens=primary.pivot(index='mode',columns='fluid',values='sensitivity_hz_per_kg_m3')

sections=[]
def h(title,body): sections.append(f'<section><h2>{html.escape(title)}</h2>{body}</section>')
def tab(d): return d.to_html(index=True,float_format=lambda x:f'{x:.6g}',border=0,classes='data')
def img(name): return f'<a href="{name}"><img loading="lazy" src="{name}" alt="{name}"></a>'
def files(names): return '<p>'+ ' · '.join(f'<a href="{n}">{n}</a>' for n in names)+'</p>'
def collaps(title,body): return '<details><summary>'+html.escape(title)+'</summary>'+body+'</details>'

status='완료' if not missing else '부분 완료 — 잠긴 파일 제외'
h('결과 범위',f'<p><b>{status}</b>. 기본연구 폴더 바로 아래 CSV만 사용. 하위 폴더와 이전 OptiPrep 자료는 제외했다. 읽은 원본은 input_manifest.csv의 SHA256으로 식별한다.</p>'+
  ('<p class="alert">읽지 못한 파일: '+', '.join(missing)+'. 에탄올 7차의 raw 대체, Allan deviation, 노이즈 결과는 미완료다. 그 모드의 밀도 교정은 현재 두 유체만 사용한다.</p>' if missing else '')+
  f'<p>공통 평가 구간: 시작 후 {setting["interval_s"][0]:g}–{setting["interval_s"][1]:g}초. 초기 10초를 일괄 제외했으며 안정화를 입증한 기준은 아니다. 가장 짧은 기록에 맞춰 끝을 통일하고 양끝 최소 1초 필터 문맥을 확보했다. 별도로 전체 기록 통계를 제공한다.</p>')
h('실험 조건과 해석', '''<table><tr><th>유체</th><th>밀도 kg/m³ (= mg/mL)</th><th>조건</th></tr>
<tr><td>DI water</td><td>997.047</td><td>25°C 기준</td></tr><tr><td>Ethanol</td><td>785.2</td><td>순수 에탄올, 25°C 가정. 순도 미확인</td></tr>
<tr><td>35%(v/v) OptiPrep</td><td>1125</td><td>밀도는 실온 실측, 공진 측정은 37°C 수욕. 공진관 내부 온도 미확인</td></tr></table>
<p class="alert">온도 및 유체 변화가 동시에 존재한다. 아래 감도와 밀도 환산 분해능은 조건 간 겉보기 값이며, 순수 밀도 감도 또는 검증된 검출한계가 아니다. 37°C 밀도를 임의 추정하거나 온도 보정을 하지 않았다.</p>
<p>CSV 시간은 호스트 재구성 시간이다. 표본 간격의 규칙성이 실제 FPGA 샘플링 클록 검증을 의미하지 않는다. 읽은 메타데이터에서 PLL 목표 대역폭 UI는 모두 80 Hz, 구동 비율은 0.3, AGC는 켜짐으로 기록되어 있다. 유효 폐루프 대역폭을 실측한 값은 아니다. 파일명 100/200은 설정값으로 임의 해석하지 않았다. OptiPrep 4·5차 CIC rate는 32764, 나머지는 32767이며 계산에는 각 CSV 시간 간격을 사용했다.</p>''')
h('주요 관측 결과', '''<ul>
<li>공통 구간 raw σ는 약 0.49–2.57 Hz지만, 1초 SG 기준선 차감 후 σ는 약 0.026–0.212 Hz다. 특히 DI 4·5차에 고주파 성분이 커서 드리프트만 제거해도 잔차가 상대적으로 크다.</li>
<li>DI 4차 약 300 Hz, DI 5차 약 395 Hz, DI 6·7차 약 60 Hz 부근에 스펙트럼 피크가 나타났다. 기계·전기적 원인은 추가 측정 없이는 단정할 수 없다.</li>
<li>무처리 ADEV는 약 0.03–0.05초에서 최저점이 관측되며, 0.1초보다 0.2초에서 커졌다. 이 데이터에서 평균시간을 늘리는 것이 항상 유리하지 않다.</li>
<li>1초 SG 기준선 제거는 0.1초 Gaussian 진폭 추정값 약 91.5%, 0.2초는 약 52.1%를 보존했다. 2초 기준선은 각각 약 98.9%, 91.5%를 보존했다. 따라서 0.2초 신호를 1초 SG 기준선 잔차로 정량화하면 큰 감쇠 보정이 필요하다.</li>
<li>관측된 0.1초 raw 평균차 기준에서 5차가 DI·에탄올 비교에 유리하고, OptiPrep에서는 7차가 유리했다. 7차는 에탄올 PLL 대표값과 DI·OptiPrep 스윕 f0를 함께 사용하므로, 모든 유체를 PLL로 계산한 별도 결과도 함께 확인해야 한다. 모든 조건에서 한 차수가 최상이라고 단정하지 않는다.</li>
<li>작은 밀도 상당 노이즈와 절대 밀도 정확도는 다르다. 4~6차 밀도 모델 RMSE는 약 2.4–8.7 Hz로, 짧은 시간척도의 주파수 변동보다 훨씬 크다.</li></ul>''')
h('공진주파수와 밀도 피팅', '<p>스윕 X/Y를 단일 공진기+복소 선형 배경으로 SEM 가중 robust 피팅했다. 에탄올 7차는 사용 가능한 경우 공통 구간 PLL 중앙값으로 대체한다. 모든 모드를 PLL 중앙값만으로 계산한 비교도 별도 제공한다.</p><p><b>1/f² = a + bρ; f(ρ) = (a+bρ)<sup>−1/2</sup>; df/dρ = −b f³/2.</b> f는 Hz, ρ는 kg/m³. 유체당 동일 가중치로 1/f² 공간 최소제곱. 아래 RMSE/R²는 주파수 공간 값이다. 세 점의 회귀 잔차 자유도는 1이며, 두 점 교정의 적합도는 의미가 없다.</p>'+tab(freqtable)+tab(coeff)+img('density_sweep_plus_ethanol7_pll.png')+collaps('모두 PLL로 계산한 비교',img('density_all_pll.png'))+collaps('스윕 모델과 잔차',img('sweep_diagnostics.png'))+files(['sweep_fits.csv','density_coefficients.csv','density_points_sensitivity.csv']))
h('유체별·차수별 겉보기 밀도 감도', '<p>아래 값은 각 유체 밀도에서의 국소 df/dρ [Hz/(kg/m³)]. 음수는 밀도 증가에 따른 주파수 감소를 의미한다. 높은 Hz 감도가 낮은 노이즈·검출한계를 보장하지 않는다.</p>'+tab(sens))
h('12가지 신호처리와 노이즈', '''<p>모든 σ는 같은 공통 구간의 모집단 표준편차(ddof=0). 처리 조건의 표본 수는 실제 CSV 시간 간격으로 초 단위에서 변환한다. SG는 2차, 중앙 정렬이다.</p>
<ul><li>raw: 처리 없음. linear: 전체 직선 제거.</li><li>local_linear: 0.1/0.2/0.5초 비중첩 구간별 직선 제거. 블록 경계 불연속이 생겨 연속 신호용으로 권장하지 않는다.</li><li>sg_baseline: 0.5/1/2초 SG 기준선을 원신호에서 차감.</li><li>median_baseline: 10ms 구간 중앙값에 1초 이동 중앙값을 적용하고 원래 시간축으로 보간하여 차감.</li><li>sg_smooth: 5/10/20ms SG 평활 신호 자체. 기준선 차감과 구분한다.</li></ul>
<p>MAD×1.4826, 중앙 95% 범위, 1초 블록 σ의 10/50/90 백분위, ppm도 CSV에 포함한다. 필터 후 σ 감소에는 대역 제한과 실제 신호 손실이 포함된다.</p>'''+tab(piv)+files(['noise_all_methods.csv','noise_comparison_matrix_hz.csv','full_record_stats.csv'])+collaps('원신호와 드리프트 제거 파형',img('raw_and_residual.png')))
for group,keys in [('mode',range(4,8)),('fluid',['di','ethanol','optiprep'])]:
    h(('차수별' if group=='mode' else '유체별')+' 노이즈 비교', ''.join(collaps(str(key),img(f'noise_{group}_{key}.png')) for key in keys))
h('Allan deviation 계산과 유효 범위', '''<p>주파수 표본의 fully overlapping Allan deviation: σ<sub>A</sub>(τ) = sqrt(mean((연속 두 τ-평균의 차이)²)/2). 각 τ에서 최소 20개 비중첩 평균 블록이 가능한 범위까지만 표시한다. 중첩 쌍의 수는 독립 표본 수나 신뢰구간 자유도가 아니다. 따라서 과도하게 좁은 신뢰구간을 표시하지 않았다.</p>
<p>그래프는 raw, 전체 선형 제거, 1초 SG 기준선 차감, 10ms SG 평활의 네 패널이다. 12가지 처리 모두의 수치는 CSV에 있다. 회색 영역은 0.1–0.2초. 필터 후 장기 ADEV 감소는 드리프트가 사라진 물리적 개선이 아니라 처리의 결과일 수 있다. raw 곡선의 최솟값도 주기성 잡음의 상쇄에 따른 골일 수 있어 최적 평균시간으로 단정하지 않는다.</p>'''+files(['allan_all_methods.csv']))
for group,keys in [('mode',range(4,8)),('fluid',['di','ethanol','optiprep'])]:
    h(('차수별 유체' if group=='mode' else '유체별 차수')+' Allan deviation', ''.join(collaps(str(key),img(f'allan_{group}_{key}_hz.png')+collaps('상대 주파수',img(f'allan_{group}_{key}_fractional.png'))+collaps('겉보기 밀도 환산',img(f'allan_{group}_{key}_density.png'))) for key in keys))
h('밀도 환산 안정도와 구분 가능한 차이', '''<p>σρ = σf/|df/dρ|. 원신호 ADEV를 밀도로 환산한 값은 안정도 지표다. 인접한 τ 길이 평균 두 개를 비교할 때 차이의 RMS는 정의상 √2 σA이므로 <b>3√2 σA/|Sρ|</b>를 3-RMS 참고 기준으로 제시한다. 정규성·정상성 검증 없이 99.7% 검출 확률이라고 해석하지 않는다.</p>
<p>기준선 차감은 지속적인 밀도 변화도 제거한다. 벌크 유체의 지속적인 차이를 판단할 때는 raw 평균/ADEV를 우선 사용한다. 교정 잔차, 온도 차이, 밀도 기준값의 오차가 포함되지 않은 수치이므로 절대 밀도 정확도와 구분해야 한다.</p>
<p>단위: kg/m³ = mg/mL; 0.001 kg/m³ = 1 µg/mL. best 항목은 제한된 τ 범위의 관측 최솟값이다.</p>'''+tab(resolution)+files(['resolution_summary.csv']))
h('0.1초·0.2초 신호 보존과 단기 구분 기준', '''<p>폭은 FWHM으로 정의한 음의 Gaussian dip을 사용했다. 각 폭의 ±3배 구간에서 직선 배경과 진폭을 함께 추정하는 선형 추정기를 만들었다. 실제 배경에 같은 추정기를 적용해 진폭 변동 σ를 계산하고, 블록 경계 위치를 바꾼 1 Hz 합성 신호의 최소 회복률 G로 보정했다: 입력 환산 기준 = 3σ/G.</p>
<p>선형 처리에서는 별도 계산한 단위 신호 응답이 배경 위 주입 결과와 동일하다. 이동 중앙값은 비선형이므로 추가로 실제 배경의 서로 다른 5개 위치에 0.01/0.1/1 Hz 펄스를 넣어 회복률을 검증했다. 이 방법의 표는 배경·입력 진폭에 따른 최소 회복률로 갱신했다. 시험한 신호 범위를 벗어난 일반적 성능을 보장하지 않는다. 99% 절대 배경 진폭 분위수도 제공하지만, 독립 검증 데이터에서 측정한 검출률/오검출률이 아니다. 실제 입자 모양이나 다중 로브 신호의 검출한계로 일반화할 수 없다.</p>
<p>아래 후보 표는 G≥0.90인 처리만 남기고 입력 환산 3σ가 작은 방법을 선택했다. 방법 선택과 평가에 같은 기록을 사용했으므로 잠정 비교다. 입자 질량 감도와 벌크 밀도 감도는 다르므로 밀도 수치는 밀도 상당값이다.</p>'''+tab(gain)+tab(best_pulse[['fluid','mode','fwhm_s','method','gain_min','input_3sigma_hz','apparent_density_input_3sigma_kg_m3']])+files(['pulse_recovery_and_thresholds.csv','signal_retention_summary.csv','pulse_threshold_preserving_90percent.csv']))
h('주기성 노이즈와 대역별 성분', '<p>Welch PSD: 8초 세그먼트, 기본 Hann 창/50% 중첩, 세그먼트별 선형 추세 제거. 0.5–500 Hz 내 상위 국소 피크와 대역별 적분 RMS를 정리했다. 이 PSD의 극저주파 분해능 및 detrending 때문에 전체 raw σ와 적분값은 일치하지 않을 수 있다. 피크의 물리적 원인은 이 데이터만으로 확정하지 않는다.</p>'+tab(spectra)+img('noise_spectra.png')+files(['spectral_noise.csv']))
h('해석의 우선순위', '''<ol><li>0.1/0.2초에서 raw ADEV와 밀도 상당값을 먼저 비교한다.</li><li>국소 노이즈는 SG 기준선 차감 등의 잔차를 사용하되, 펄스 보존율과 함께 판단한다.</li><li>raw σ는 장기 드리프트 영향을 포함한다. 측정 시간이 다른 전체 기록 σ만으로 차수 순위를 정하지 않는다.</li><li>장기 밀도 측정에는 raw/시간 평균값과 온도 기록이 필요하다. 짧은 창 기준선 차감으로 장기 안정도가 향상되었다고 주장하지 않는다.</li><li>유체별 각 1회 기록으로 반복 재현성·온도 계수·절대 밀도 검출한계를 검증할 수 없다.</li></ol>''')
h('출처·재현성', '''<p><a href="https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication1065.pdf">NIST SP1065: Allan deviation</a> · <a href="https://nvlpubs.nist.gov/nistpubs/ir/2019/NIST.IR.7383-2019.pdf">물의 밀도</a> · <a href="https://epasa.org.za/ethanol/physical-properties.html">에탄올 밀도</a></p><p>원본 CSV는 변경하지 않았다. 프로그램은 diagnostics/analyze_current_fluids.py와 report_current_fluids.py. 백색잡음 ADEV의 τ^-1/2 관계, SG FFT 구현과 scipy savgol_filter 내부 구간 일치, 진폭 추정기의 상수 배경 제거를 수치 검증했다.</p>'''+files(['input_manifest.csv','settings.json','missing_inputs.json']))
css='body{font-family:Malgun Gothic,Arial,sans-serif;max-width:1200px;margin:40px auto;padding:0 24px;color:#243447;line-height:1.65}h1{font-size:30px}h2{margin-top:38px}table{border-collapse:collapse;font-size:12px;display:block;overflow-x:auto}th,td{padding:7px 10px;border-bottom:1px solid #dbe3eb;white-space:nowrap;text-align:right}th{background:#e9f0f5}img{max-width:100%;height:auto}a{color:#196ca3}summary{cursor:pointer;font-weight:bold;padding:10px;background:#edf3f7;margin-top:10px}.alert{background:#fff1da;padding:15px;border-left:4px solid #da982c}section{margin-bottom:26px}'
(OUT/'report.html').write_text('<!doctype html><html lang="ko"><meta charset="utf-8"><title>유체·차수별 공진·노이즈·밀도 분석</title><style>'+css+'</style><h1>유체·차수별 공진·노이즈·밀도 분석</h1>'+''.join(sections)+'</html>',encoding='utf-8')
print('REPORT',OUT/'report.html');print('MISSING',missing)
print(resolution[['fluid','mode','sensitivity_hz_per_kg_m3','adev_0.1s_hz','adev_0.2s_hz','best_tau_s','best_adev_hz']].to_string(index=False))
print(gain.to_string(index=False))
