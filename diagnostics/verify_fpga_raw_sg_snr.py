"""Offline raw-minus-SG verification on fixed retained FPGA event lists."""
from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/fpga_raw_sg_snr_6th_7th'
OUT.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':['Malgun Gothic','DejaVu Sans'],'font.size':11,
 'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False})
allrows=[]; provenance=[]; traces={}
for mode in [6,7]:
    folder=ROOT/f'Particle_data/processed/20260918/particle_graphs_20260918_{mode}thmode_BW40_FPGA'
    meta=json.loads((folder/'retained_review.json').read_text(encoding='utf-8'))
    source=Path(meta['source'])
    if not source.is_file(): source=ROOT/'Particle_data/raw'/source.name
    data=pd.read_csv(source,comment='#',usecols=['Time_s','Frequency_Hz'])
    events=pd.read_csv(folder/'retained_review.csv')
    t=data.Time_s.to_numpy(); f=data.Frequency_Hz.to_numpy()
    assert len(t)==meta['sample_count'] and np.isfinite(f).all() and np.isfinite(t).all()
    dt=np.diff(t); assert (dt>0).all() and dt.max()<1.5*np.median(dt)
    fs=1/np.median(dt)
    provenance.append({'mode':mode,'source':str(source),'sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'events_source':str(folder/'retained_review.csv'),'count':len(events),'fs':fs,
        'backend':meta['metadata']['Backend'],'target_bw_hz':meta['metadata']['PLL_target_bandwidth_Hz'],
        'particle_diameter_recorded_um':[meta['metadata']['Particle_size_min_um'],meta['metadata']['Particle_size_max_um']]})
    for seconds in [.5,1.,2.]:
        window=int(round(fs*seconds))|1
        baseline=savgol_filter(f,window,2,mode='interp')
        r=f-baseline
        half=(window-1)/(2*fs)
        # Same background samples for all window lengths: exclude the largest SG support + .1 s.
        guard=1.1
        eligible=(t>=t[0]+1.1)&(t<=t[-1]-1.1)
        for _,e in events.iterrows():
            eligible &= ~((t>=e.event_start_s-guard)&(t<=e.event_end_s+guard))
        for i,e in events.iterrows():
            before=eligible&(t>=e.event_start_s-guard-1)&(t<=e.event_start_s-guard)
            after=eligible&(t>=e.event_end_s+guard)&(t<=e.event_end_s+guard+1)
            signal=(t>=e.event_start_s)&(t<=e.event_end_s)
            assert signal.sum()>10
            nb,na=before.sum(),after.sum()
            assert nb>=.8*fs and na>=.8*fs, 'Insufficient clean local baseline'
            background=r[before|after]
            sigma=float(np.std(background,ddof=1))
            ref=float(np.median(background))
            depth=float(ref-np.quantile(r[signal],.05))
            peak=float(ref-np.min(r[signal]))
            snr=depth/sigma
            allrows.append(dict(mode=mode,sg_window_s=seconds,sg_samples=window,event=i+1,
                time_s=e.time_s,start_s=e.event_start_s,end_s=e.event_end_s,duration_s=e.duration_s,
                depth_p05_hz=depth,peak_depth_hz=peak,sigma_hz=sigma,snr=snr,
                snr_db=20*np.log10(snr) if snr>0 else np.nan,threshold_10sigma_hz=10*sigma,
                margin_vs_10sigma=snr/10,pass_10sigma=snr>=10,
                peak_snr=peak/sigma,peak_pass_10sigma=peak/sigma>=10,
                before_sigma_hz=np.std(r[before],ddof=1),after_sigma_hz=np.std(r[after],ddof=1),
                before_start_s=t[before][0],before_end_s=t[before][-1],
                after_start_s=t[after][0],after_end_s=t[after][-1],
                before_n=int(nb),after_n=int(na)))
        if seconds==1: traces[mode]=(t,f,baseline,r,events)

results=pd.DataFrame(allrows)
results.to_csv(OUT/'all_events_and_windows.csv',index=False,encoding='utf-8-sig')
primary=results[results.sg_window_s==1].copy()
primary.to_csv(OUT/'snr_1s_per_event.csv',index=False,encoding='utf-8-sig')
summary=results.groupby(['mode','sg_window_s']).agg(count=('snr','size'),
    snr_min=('snr','min'),snr_median=('snr','median'),snr_mean=('snr','mean'),snr_max=('snr','max'),
    passed=('pass_10sigma','sum'),peak_passed=('peak_pass_10sigma','sum'),
    sigma_median_hz=('sigma_hz','median'),depth_median_hz=('depth_p05_hz','median')).reset_index()
summary['failed']=summary['count']-summary['passed']
summary['pass_percent']=100*summary.passed/summary['count']
summary.to_csv(OUT/'summary.csv',index=False,encoding='utf-8-sig')
settings={'sources':provenance,'primary_sg_window_s':1,'sg_order':2,'sg_mode':'interp',
 'noise':'Combined pre/post residual sample standard deviation, ddof=1; no extra detrend/smoothing.',
 'background_intervals':'1-second each side, 1.1-second guard from event edges; all retained events padded by 1.1 seconds excluded.',
 'depth':'Median background residual minus fifth percentile of residual inside saved event bounds.',
 'snr':'depth / sigma, amplitude ratio; dB=20 log10(SNR)',
 'pass':'SNR >= 10; margin is SNR/10',
 'peak_check':'Also report median background minus minimum sample, so peak/RMS convention can be checked.',
 'sensitivity_check':'0.5, 1 and 2 second SG windows, using identical event and background samples.',
 'scope':'Fixed retained candidates, not all true passages or a validated detection rate. No recalibration of masses.'}
(OUT/'settings.json').write_text(json.dumps(settings,ensure_ascii=False,indent=2),encoding='utf-8')
print(summary.to_string(index=False))
print(primary[['mode','event','time_s','depth_p05_hz','sigma_hz','snr','margin_vs_10sigma','pass_10sigma','peak_snr']].round(4).to_string(index=False))

fig,axs=plt.subplots(1,2,figsize=(13,5.6),sharey=True)
fig.subplots_adjust(left=.08,right=.97,top=.77,bottom=.20,wspace=.13)
fig.suptitle('FPGA 6차·7차: raw − SG 입자 신호의 10σ 기준 검증',x=.08,y=.96,ha='left',fontsize=20,fontweight='bold')
fig.text(.08,.875,'2026.09.18 / 목표 BW 40 Hz / SG 1초·2차 / 저장 후보 30개 / 동일한 분석 조건',fontsize=11,color='#526079')
for ax,mode in zip(axs,[6,7]):
    q=primary[primary['mode']==mode]
    colors=np.where(q.pass_10sigma,'#087f83','#db7c26')
    ax.bar(q.event,q.snr,color=colors,width=.7)
    ax.axhline(10,color='#b64242',lw=1.5,ls='--',label='10σ 기준')
    ax.set_title(f'{mode}차: {q.pass_10sigma.sum()}/{len(q)} 통과 · 중앙 SNR {q.snr.median():.2f}',fontsize=14,fontweight='bold')
    ax.set_xlabel('기존 후보 번호'); ax.set_xticks(q.event)
    ax.grid(axis='y',alpha=.18); ax.set_axisbelow(True)
    ax.legend(frameon=False,fontsize=10)
    for e in q.itertuples():
        ax.text(e.event,e.snr+.22,f'{e.snr:.1f}',ha='center',fontsize=8)
axs[0].set_ylabel('잔차 깊이 / 주변 잔차 σ (배)')
axs[0].set_ylim(0,max(12,primary.snr.max()+2))
fig.text(.08,.09,'깊이: 이벤트 내부 잔차의 5% 분위수 기준. σ: 이벤트와 1.1초 이상 떨어진 전후 각 1초의 잔차 표준편차.',fontsize=10,color='#526079')
fig.text(.08,.045,'기존 선정 후보의 기준 충족 비율이며 전체 검출률이 아님. 모드 자체의 우열은 이 두 기록만으로 확정할 수 없음.',fontsize=10,color='#526079')
fig.savefig(OUT/'snr_comparison.png',dpi=180); plt.close(fig)

# Every candidate is rendered for waveform and reference-window inspection.
for mode,(t,f,b,r,events) in traces.items():
    q=primary[primary['mode']==mode]
    for start in range(0,len(q),4):
        part=q.iloc[start:start+4]
        fig,axs=plt.subplots(len(part),2,figsize=(13,3*len(part)),squeeze=False)
        for (ax0,ax1),e in zip(axs,part.itertuples()):
            mask=(t>=e.before_start_s-.05)&(t<=e.after_end_s+.05)
            tm=t[mask]-e.time_s
            ref=float(np.interp(e.time_s,t,b))
            ax0.plot(tm,f[mask]-ref,color='#708096',lw=.5)
            ax0.plot(tm,b[mask]-ref,color='#e38c28',lw=1.4)
            ax1.plot(tm,r[mask],color='#087f83',lw=.5)
            ax1.axhline(-10*e.sigma_hz,color='#b64242',ls='--',lw=1)
            for ax in [ax0,ax1]:
                ax.axvspan(e.start_s-e.time_s,e.end_s-e.time_s,color='#d5e5fc',alpha=.6)
                for a,z in [(e.before_start_s,e.before_end_s),(e.after_start_s,e.after_end_s)]:
                    ax.axvspan(a-e.time_s,z-e.time_s,color='#d6eadb',alpha=.45)
                ax.grid(alpha=.15);ax.set_xlabel('Relative time (s)'); ax.set_ylabel('Hz')
            ax0.set_title(f'{mode}차 #{e.event} · {e.time_s:.3f}s · Raw + SG')
            ax1.set_title(f'SNR {e.snr:.2f} / 10σ 대비 {e.margin_vs_10sigma:.2f}배 / '+('충족' if e.pass_10sigma else '미달'))
        fig.tight_layout()
        fig.savefig(OUT/f'waveforms_mode{mode}_{start//4+1}.png',dpi=105);plt.close(fig)

lines=['# FPGA 6차·7차 raw−SG SNR 검증','',
 '9월 18일 FPGA / 목표 BW 40 Hz / DI water 기록. 원본 메타데이터의 SS 입자 크기 범위는 130–155 μm. 별도 물성 계산 UI에는 190–220 μm가 남아 있어 크기는 독립 확인 필요. 본 계산은 질량 환산을 하지 않음.',
 '', '## 계산 기준',
 '- 주 기준: 중심 SG 1초, 2차 다항식의 기준선을 원신호에서 차감. 추가 평활이나 선형 보정 없음.',
 '- 신호 깊이: 주변 잔차 중앙값 − 기존 이벤트 내부 잔차의 5% 분위수. 단일 최저 표본의 영향을 줄인 지표이며, 최대 깊이 기반 peak/RMS도 CSV에 함께 수록.',
 '- σ: 이벤트 시작·끝에서 1.1초 떨어진 전후 각 1초 구간의 잔차를 합친 표본 표준편차(ddof=1). 다른 저장 이벤트의 ±1.1초도 제외.',
 '- SNR = 깊이/σ. 통과는 SNR ≥ 10. 10σ 대비 여유 배수 = SNR/10. 진폭비 기준 10은 20 dB.',
 '- 기존 9/21 그림의 짧은 주변 구간과 달리, 이번에는 더 넓은 전후 각 1초를 사용하고 이벤트 경계로부터 guard를 확보함.',
 '', '## 1초 SG 결과',
 '|모드|후보 수|SNR 중앙값|SNR 범위|10σ 통과/전체|통과:미달|',
 '|---|---:|---:|---|---|---|']
for e in summary[summary.sg_window_s==1].itertuples():
    lines.append(f'|{e.mode}차|{e.count}|{e.snr_median:.3f}|{e.snr_min:.3f}–{e.snr_max:.3f}|{e.passed}/{e.count}|{e.passed}:{e.failed}|')
lines+=['','## SG 창 길이 민감도','|모드|SG 창(초)|SNR 중앙값|5% 깊이 기준 통과|최대 깊이 기준 통과|','|---|---|---|---|---|']
for e in summary.itertuples():
    lines.append(f'|{e.mode}|{e.sg_window_s}|{e.snr_median:.3f}|{e.passed}/{e.count}|{e.peak_passed}/{e.count}|')
lines+=['','## 해석 제한',
 '- 이미 저장된 후보 6차 16개, 7차 14개를 고정해 검증. 최초 후보 추출 문턱은 각각 6배와 7배 등의 서로 다른 설정이며, 이 검증의 10σ 정의와 동일하지 않음.',
 '- 후보 목록 상태는 미검토. 실제 입자 통과의 정답 라벨이나 누락 목록이 없어, 이 결과를 전체 검출률 또는 감도/특이도로 해석할 수 없음.',
 '- SG 차감은 입자 폭에 따라 진폭과 형상을 바꿈. 창 길이 민감도 표를 함께 해석해야 함.',
 '- 대역폭은 UI 목표값이며 실제 폐루프 대역폭이 동일함을 보증하지 않음.',
 '- 두 모드는 서로 다른 측정 세션. 기록 내 성능 비교이며 모드 차이만으로 원인을 확정하지 않음.',
 '- 원본과 기존 후보 목록은 수정하지 않음. 모든 30개 후보의 파형 및 노이즈 구간을 별도 PNG로 저장함.']
(OUT/'report.md').write_text('\n'.join(lines),encoding='utf-8')
