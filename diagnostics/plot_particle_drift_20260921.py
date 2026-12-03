"""Reproducible offline figures for the retained 2026-09-21 particle run."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs' / 'particle_drift_20260921'
OUT.mkdir(parents=True, exist_ok=True)
SOURCE = ROOT / 'Particle_data/raw/raw_20260921_5thmode_SR560.csv'
REVIEW = ROOT / 'Particle_data/processed/20260921/particle_graphs_20260921_FPGA_SR560_5thmode_BW80/retained_review.csv'
data = pd.read_csv(SOURCE, comment='#', low_memory=False)
events = pd.read_csv(REVIEW)
t = data.Time_s.to_numpy()
f = data.Frequency_Hz.to_numpy()
assert np.isfinite(t).all() and np.isfinite(f).all() and (np.diff(t)>0).all()
fs = 1 / np.median(np.diff(t))
window = int(round(fs)) | 1
base = savgol_filter(f, window, 2, mode='interp')
res = f-base
plt.rcParams.update({'font.family':['Malgun Gothic','DejaVu Sans'], 'font.size':11,
    'axes.unicode_minus':False, 'axes.spines.top':False, 'axes.spines.right':False,
    'svg.fonttype':'none'})
rows=[]
for i,e in events.iterrows():
    x=t-e.time_s
    # Fixed shoulders, outside the event and the SG half-window influence.
    shoulders=(np.abs(x)>=.65)&(np.abs(x)<=1.05)
    slope, intercept=np.polyfit(x[shoulders], f[shoulders], 1)
    em=(t>=e.event_start_s)&(t<=e.event_end_s)
    noise=np.std(res[shoulders],ddof=1)
    depth=np.median(res[shoulders])-np.quantile(res[em],.05)
    rows.append(dict(event=i+1,time_s=e.time_s,start=e.event_start_s,end=e.event_end_s,
        slope_hz_s=slope,noise_hz=noise,residual_depth_hz=depth,contrast=depth/noise,
        raw_reference_depth_hz=e.depth_hz,intercept=intercept))
stats=pd.DataFrame(rows)
stats.to_csv(OUT/'all_event_metrics.csv',index=False)
print(stats.round(4).to_string(index=False))
fig,axs=plt.subplots(6,5,figsize=(18,17))
for ax,(_,e) in zip(axs.flat,stats.iterrows()):
    m=np.abs(t-e.time_s)<=1.1
    ax.plot(t[m]-e.time_s,f[m]-e.intercept,color='#63748b',lw=.55)
    ax.plot(t[m]-e.time_s,base[m]-e.intercept,color='#de8624',lw=1)
    ax.set_title(f'#{int(e.event)}  {e.time_s:.2f}s  slope {e.slope_hz_s:+.2f}')
    ax.grid(alpha=.18)
axs.flat[-1].set_visible(False)
fig.tight_layout()
fig.savefig(OUT/'selection_contact_sheet.png',dpi=100)
plt.close(fig)

COLORS = {'raw':'#66758a','sg':'#ea8a23','res':'#087f83','band':'#dbeafb'}
def style(ax):
    ax.grid(alpha=.16)
    ax.tick_params(labelsize=10)
    ax.set_axisbelow(True)

selected=[12,19,24]
titles=['상승하는 기준선','큰 하강 후 회복하는 기준선','거의 평탄한 기준선']
fig,axs=plt.subplots(2,3,figsize=(15.6,8.3),sharex='col',sharey='row')
fig.subplots_adjust(left=.075,right=.98,bottom=.16,top=.79,wspace=.12,hspace=.22)
fig.suptitle('변하는 기준선을 제거하면 입자 통과 신호가 드러난다',x=.075,y=.975,ha='left',fontsize=23,fontweight='bold')
fig.text(.075,.92,'2026.09.21 반복실험  ·  5차 모드 / FPGA PLL / SR560  ·  동일한 SG 설정으로 세 구간 비교',fontsize=12,color='#526079')
fig.text(.075,.868,'위: 원신호 + SG 기준선     아래: raw − SG     파란 음영: 기존에 선정한 입자 통과 구간',fontsize=12)
for col,(event,title) in enumerate(zip(selected,titles)):
    e=stats.iloc[event-1]
    m=np.abs(t-e.time_s)<=1.1
    x=t[m]-e.time_s
    # Offset only, not a slope correction or amplitude normalization.
    offset=float(np.interp(e.time_s,t,base))
    axs[0,col].plot(x,f[m]-offset,color=COLORS['raw'],lw=.55,label='Raw',rasterized=True)
    axs[0,col].plot(x,base[m]-offset,color=COLORS['sg'],lw=2.2,label='SG baseline')
    axs[1,col].plot(x,res[m],color=COLORS['res'],lw=.65,rasterized=True)
    axs[0,col].set_title(f'{title}\n이벤트 #{event} · {e.time_s:.3f} s',fontsize=13,fontweight='bold',pad=13)
    for ax in axs[:,col]:
        ax.axvspan(e.start-e.time_s,e.end-e.time_s,color=COLORS['band'],alpha=.8,zorder=0)
        ax.set_xlim(-1.1,1.1)
        style(ax)
    axs[1,col].axhline(0,color='#7c8999',ls='--',lw=.9)
    axs[1,col].set_xlabel('이벤트 중심 기준 시간 (s)')
    axs[1,col].text(.04,.08,f'잔차 깊이 {e.residual_depth_hz:.2f} Hz\n주변 잔차 σ {e.noise_hz:.3f} Hz',transform=axs[1,col].transAxes,fontsize=11,
                       bbox={'facecolor':'white','edgecolor':'none','alpha':.9})
axs[0,0].set_ylabel('주파수 변화 (Hz)\n각 구간 SG 중심값 기준')
axs[1,0].set_ylabel('Raw − SG (Hz)')
axs[0,0].set_ylim(-2.1,2.9)
axs[1,0].set_ylim(-2.1,.65)
axs[0,0].legend(loc='upper right',fontsize=9,frameon=False)
fig.text(.075,.075,f'SG: {window}표본 ≈ 1.000초, 2차 다항식, 중심 창  ·  세 열의 축 범위 동일, 진폭 정규화 없음',fontsize=10,color='#526079')
fig.text(.075,.04,'하강 사례의 입자 통과 시점은 회복 구간이다. SG 차감은 신호 진폭·형상을 바꿀 수 있으며, 그림은 오프라인 가시화 결과이다.',fontsize=10,color='#526079')
fig.savefig(OUT/'01_selected_comparison.png',dpi=220)
fig.savefig(OUT/'01_selected_comparison.svg')
plt.close(fig)

# Preserve extrema in overview display rather than averaging short particle dips away.
def envelope_indices(mask,block=18):
    ids=np.flatnonzero(mask)
    use=[]
    for k in range(0,len(ids),block):
        q=ids[k:k+block]
        use.extend([q[np.argmin(f[q])],q[np.argmax(f[q])],q[np.argmin(res[q])],q[np.argmax(res[q])]])
    return np.unique(use)

fig,axs=plt.subplots(3,1,figsize=(15.6,9),sharex=True,gridspec_kw={'height_ratios':[.6,1.25,1]})
fig.subplots_adjust(left=.08,right=.975,top=.84,bottom=.13,hspace=.25)
fig.suptitle('왕복 구동 중 반복되는 drift와 입자 신호의 분리',x=.08,y=.965,ha='left',fontsize=23,fontweight='bold')
fig.text(.08,.911,'2026.09.21  ·  연속 구간 10–75초  ·  음영은 기존 입자 이벤트 15개  ·  전체 29개에서 선택',fontsize=12,color='#526079')
mask=(t>=10)&(t<=75)
idx=envelope_indices(mask)
command=data.PressureCommand_A_V.to_numpy()-data.PressureCommand_B_V.to_numpy()
changes=np.flatnonzero(np.r_[True,np.diff(command)!=0])
ci=np.unique(np.r_[changes,np.flatnonzero(mask)[[0,-1]]])
ci=ci[(t[ci]>=10)&(t[ci]<=75)]
axs[0].step(t[ci],command[ci],where='post',color='#7254a3',lw=1.6)
axs[0].set_ylabel('구동 명령\nA − B (V)')
axs[0].set_yticks([-.2,0,.2])
axs[0].set_ylim(-.28,.28)
ref=21440
axs[1].plot(t[idx],f[idx]-ref,color=COLORS['raw'],lw=.65,label='Raw')
bi=np.flatnonzero(mask)[::20]
axs[1].plot(t[bi],base[bi]-ref,color=COLORS['sg'],lw=1.8,label='SG baseline (1 s)')
axs[1].set_ylabel('주파수 − 21,440 (Hz)')
axs[1].legend(loc='upper right',frameon=False,ncol=2,fontsize=10)
axs[2].plot(t[idx],res[idx],color=COLORS['res'],lw=.6)
axs[2].axhline(0,color='#7c8999',ls='--',lw=.8)
axs[2].set_ylabel('Raw − SG (Hz)')
axs[2].set_xlabel('측정 시간 (s)')
for _,e in stats.iterrows():
    if 10<=e.time_s<=75:
        for ax in axs[1:]:
            ax.axvspan(e.start,e.end,color=COLORS['band'],alpha=.8,zorder=0)
        axs[2].annotate(str(int(e.event)),(e.time_s,.47),ha='center',fontsize=9,color='#526079')
for ax in axs:
    style(ax)
    ax.set_xlim(10,75)
axs[2].set_ylim(-2,.75)
fig.text(.08,.065,'입자 이벤트 #1–15가 잔차의 음의 피크로 드러난다. 구동 전압은 명령값이며, 이 기록에는 실측 압력이 없다.',fontsize=11,color='#526079')
fig.text(.08,.035,'동일한 1초 SG 기준선을 전체 기록에 적용. 압력 전환의 빠른 과도응답까지 모두 제거되는 것은 아니다.',fontsize=10,color='#526079')
fig.savefig(OUT/'02_repeated_events_overview.png',dpi=220)
plt.close(fig)

# An especially curved baseline makes the separation mechanism easy to see.
e=stats.iloc[0]
m=np.abs(t-e.time_s)<=1.5
fig,axs=plt.subplots(2,1,figsize=(11,7.5),sharex=True)
fig.subplots_adjust(left=.11,right=.97,top=.82,bottom=.15,hspace=.22)
fig.suptitle('큰 하강·회복 drift에 겹친 입자 신호',x=.11,y=.96,ha='left',fontsize=21,fontweight='bold')
fig.text(.11,.9,'이벤트 #1 · 12.413초  /  넓은 기준선 변화와 짧은 입자 통과를 분리',fontsize=12,color='#526079')
axs[0].plot(t[m],f[m]-21440,color=COLORS['raw'],lw=.7,label='Raw')
axs[0].plot(t[m],base[m]-21440,color=COLORS['sg'],lw=2,label='SG baseline (1 s)')
axs[1].plot(t[m],res[m],color=COLORS['res'],lw=.7)
axs[0].legend(frameon=False)
axs[0].set_ylabel('주파수 − 21,440 (Hz)')
axs[1].set_ylabel('Raw − SG (Hz)')
axs[1].set_xlabel('측정 시간 (s)')
axs[1].axhline(0,color='#7c8999',ls='--',lw=.8)
for ax in axs:
    ax.axvspan(e.start,e.end,color=COLORS['band'],alpha=.8,zorder=0)
    ax.set_xlim(e.time_s-1.5,e.time_s+1.5)
    style(ax)
fig.text(.11,.065,'SG: 1초, 2차 다항식  ·  음영: 기존 입자 통과 구간  ·  진폭 보존을 보장하는 정량 보정은 아님',fontsize=10,color='#526079')
fig.savefig(OUT/'03_large_drift_detail.png',dpi=220)
plt.close(fig)

summary={'source':str(SOURCE),'events_source':str(REVIEW),'sample_count':len(t),
    'fs_from_median_dt':fs,'max_dt_s':float(np.max(np.diff(t))),
    'sg_window_samples':window,'sg_order':2,'sg_mode':'interp','selected_events':selected,
    'all_retained_count':len(stats),'residual_contrast_range':[float(stats.contrast.min()),float(stats.contrast.max())],
    'classification_note':'There is no pure falling-at-event example among these retained events; the falling context recovers at passage.',
    'reprocessing_note':'These figures newly reprocess original raw data; the exact historical GUI SG setting was not found in retained metadata.'}
(OUT/'analysis_settings.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
report='''# 압력 구동 반복실험에서 baseline drift와 입자 통과 신호 분리

2026년 9월 21일 FPGA·SR560 기반 5차 모드 반복 측정 원신호를 재처리했다.
기존 선정 이벤트 29개에 같은 SG 기준선(3051표본, 약 1초, 2차 다항식)을 적용하고 raw − SG 잔차를 계산했다.

## 권장 그림
1. 01_selected_comparison.png: 본문용. 상승 #12, 큰 하강 후 회복 #19, 거의 평탄 #24를 동일 축과 동일 필터로 비교.
2. 02_repeated_events_overview.png: 반복성 근거. 10–75초 연속 구간의 압력 구동 명령, raw+SG, residual.
3. 03_large_drift_detail.png: 원리 설명 보조. 큰 곡률의 drift에 겹친 첫 입자 통과를 확대.

## 보고 문구
압력 구동으로 입자를 반복 이동시키는 동안 발생한 baseline drift를 Savitzky–Golay 기준선으로 추정하고, 원신호에서 차감하여 입자 통과에 따른 짧은 주파수 하강 신호를 가시화하였다. 상승, 큰 하강 후 회복, 거의 평탄한 기준선에서 동일 처리 조건으로 입자 신호가 구분됨을 확인하였다.

## 해석 및 재현 조건
- 원본 raw와 기존 이벤트 목록을 사용한 새로운 오프라인 그림이다. 과거 GUI의 정확한 SG 설정은 저장된 검토 메타데이터에서 확인되지 않았다.
- 1초 중심 SG를 전체 신호에 적용하고 차감했다. 추가 평활, 진폭 정규화, 이벤트별 필터 변경은 하지 않았다.
- 첫 그림의 raw는 각 이벤트 중심 SG 값만 빼서 수직 위치를 맞췄다. 각 행의 축 범위는 모든 열에서 같다.
- 상승/하강은 기준선 변화의 문맥이다. 선정된 하강 사례는 입자 통과 순간에는 회복 중이므로 순수 하강 중 검출을 증명하지 않는다.
- 측정 시간은 호스트 재구성 시간이다. 구동 명령은 기록되어 있지만 실제 압력은 비어 있어 drift의 압력 인과관계를 단독 입증하지 않는다.
- 잔차 깊이 = 이벤트 중심에서 0.65–1.05초 떨어진 양쪽 구간 잔차 중앙값 − 이벤트 내부 잔차 5% 분위수. 주변 σ는 같은 양쪽 구간 잔차 표준편차(ddof=1).
- 잔차 깊이/주변 σ는 기존 선정 이벤트의 대비 지표이며, 독립적인 검출 정확도나 물리적 주파수 변화량의 보존율이 아니다.
- 중심 SG는 미래 표본을 사용한다. 온라인 처리 성능은 이 결과로 검증되지 않는다.
- SG 차감은 입자 진폭과 형상, 주변 overshoot를 바꿀 수 있다. 질량·밀도 정량에는 필터 전달 특성 또는 원신호의 국소 기준선 기반 깊이를 별도로 확인해야 한다.
- all_event_metrics.csv는 기존 29개 이벤트 전체의 계산 결과를 담는다. net slope는 중심 ±0.65–1.05초의 raw 선형 피팅 값으로, 이벤트 순간 기울기가 아니다.
'''
(OUT/'figure_notes.md').write_text(report,encoding='utf-8')
print(json.dumps(summary,ensure_ascii=True,indent=2))
