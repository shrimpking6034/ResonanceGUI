"""Reproducible two-density calibration; source files remain unchanged."""
from pathlib import Path
import sys, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from resonance_fit import fit_complex_resonance, model_response, assess_fit_quality

OUT = ROOT / 'outputs' / 'density_calibration'
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family':'Malgun Gothic', 'axes.unicode_minus':False,
                     'axes.spines.top':False, 'axes.spines.right':False})
rows, curves = [], {}
cache = OUT / 'sweep_fits.json'
if cache.exists():
    rows = json.loads(cache.read_text(encoding='utf-8'))
for path in sorted((ROOT / '기본연구').glob('fpga_sweep_*.csv')):
    name = path.stem.split('_')
    fluid, mode = name[2], int(name[3].replace('th',''))
    d = pd.read_csv(path, comment='#')
    f, x, y = (d[c].to_numpy() for c in ['Frequency_Hz','X_counts','Y_counts'])
    match = next((r for r in rows if r['source']==path.name), None)
    if match is None:
        fit = fit_complex_resonance(f,x,y,d.X_SEM_counts,d.Y_SEM_counts)
        quality = assess_fit_quality(f,x,y,fit)
        match = dict(source=path.name,fluid=fluid,mode=mode,f0_hz=fit.f0_hz,
            q=fit.q,linewidth_hz=fit.linewidth_hz,success=fit.success,
            complex_r2=quality.complex_r_squared,nrmse=quality.normalized_rmse,
            quality_accepted=quality.accepted,quality_reasons=list(quality.reasons),
            parameters=fit.parameters.tolist(),sign=fit.resonance_sign,
            peak_sample_hz=float(f[np.argmax(np.hypot(x,y))]))
        rows.append(match)
        cache.write_text(json.dumps(rows,indent=2,ensure_ascii=False),encoding='utf-8')
    pred = model_response(f,match['parameters'],np.mean(f),match['sign'])
    curves[(fluid,mode)] = (f,x+1j*y,pred)
    print(fluid,mode,match['f0_hz'],match['q'],match['complex_r2'],flush=True)

rho_di, rho_opt = 1000.,1125.
cal=[]
for n in [4,5,6]:
    water = next(r for r in rows if r['fluid']=='di' and r['mode']==n)
    opt = next(r for r in rows if r['fluid']=='optiprep' and r['mode']==n)
    fw,fo = water['f0_hz'],opt['f0_hz']
    b=(fo**-2-fw**-2)/(rho_opt-rho_di)
    a=fw**-2-b*rho_di
    cal.append(dict(mode=n,rho_di_assumed_kg_m3=rho_di,rho_opt_measured_kg_m3=rho_opt,
        di_f0_hz=fw,opt_f0_hz=fo,delta_f_hz=fo-fw,
        secant_hz_per_kg_m3=(fo-fw)/(rho_opt-rho_di),a_s2=a,b_s2_per_kg_m3=b,
        relative_shift_percent=100*(fo/fw-1),effective_density_offset_kg_m3=a/b))
pd.DataFrame(cal).to_csv(OUT/'density_calibration.csv',index=False)
pd.DataFrame([{k:v for k,v in r.items() if k not in ['parameters','quality_reasons']} for r in rows]).to_csv(OUT/'resonance_summary.csv',index=False)
fig,axes=plt.subplots(2,3,figsize=(14,8))
colors={'di':'#2b70b0','optiprep':'#dc8225'}
for col,n in enumerate([4,5,6]):
    for fluid in ['di','optiprep']:
        f,z,p=curves[(fluid,n)]
        scale=np.max(np.abs(z))
        axes[0,col].plot(f/1000,abs(z)/scale,'.',ms=2,alpha=.55,color=colors[fluid])
        axes[0,col].plot(f/1000,abs(p)/scale,color=colors[fluid],label=fluid)
        axes[1,col].plot(f/1000,abs(z-p)/scale,color=colors[fluid],lw=1)
    axes[0,col].set_title(f'{n}차 모드 · 진폭 정규화 / 복소 피팅')
    axes[0,col].legend()
    axes[0,col].set_ylabel('Amplitude / measured maximum')
    axes[1,col].set_ylabel('|complex residual| / maximum')
    for a in axes[:,col]: a.set_xlabel('Frequency (kHz)'); a.grid(alpha=.2)
fig.tight_layout(); fig.savefig(OUT/'sweep_fit_check.png',dpi=150); plt.close(fig)

fig,axes=plt.subplots(1,3,figsize=(14,4.8))
for ax,c in zip(axes,cal):
    rho=np.linspace(rho_di,rho_opt,200)
    freq=1/np.sqrt(c['a_s2']+c['b_s2_per_kg_m3']*rho)
    ax.plot(rho,freq,color='#4d6c9b',label='두 점 교정: 1/f² = a + bρ')
    ax.scatter([rho_di,rho_opt],[c['di_f0_hz'],c['opt_f0_hz']],c=['#2b70b0','#dc8225'],s=65,zorder=3)
    ax.set_title(f"{c['mode']}차: Δf = {c['delta_f_hz']:.1f} Hz\n평균 감도 {c['secant_hz_per_kg_m3']:.3f} Hz/(kg/m³)")
    ax.set_xlabel('Density (kg/m³)'); ax.set_ylabel('Fitted resonance frequency (Hz)')
    ax.ticklabel_format(axis='y',style='plain',useOffset=False); ax.grid(alpha=.2)
fig.suptitle('DI water → 35%(v/v) OptiPrep: 밀도 교정 (잠정)',fontsize=16)
fig.text(.5,.015,'DI 1,000 kg/m³ 가정 · OptiPrep 실측 1,125 kg/m³ · 두 점 교정 / 피팅 구간에 따른 편차 있음',ha='center',fontsize=10)
fig.tight_layout(rect=[0,.055,1,.91]); fig.savefig(OUT/'density_calibration.png',dpi=170); plt.close(fig)
print(json.dumps(cal,indent=2),flush=True)
