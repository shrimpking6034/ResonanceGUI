"""Top-level current files only. Offline analysis, no acquisition changes."""
from pathlib import Path
import sys,re,json,hashlib
import numpy as np
import pandas as pd
from scipy.signal import savgol_coeffs,fftconvolve,welch,detrend
from scipy.ndimage import median_filter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from resonance_fit import fit_complex_resonance,model_response
SRC=ROOT/'기본연구'; OUT=ROOT/'outputs/current_fluid_analysis'
OUT.mkdir(parents=True,exist_ok=True)
RHO={'ethanol':785.2,'di':997.047,'optiprep':1125.}
COL={'ethanol':'#8c54b5','di':'#2476b9','optiprep':'#de8128'}
MODCOL={4:'#2379b5',5:'#d98329',6:'#26916b',7:'#9254af'}
METHODS=['raw','linear','local_linear_0.1s','local_linear_0.2s','local_linear_0.5s',
         'sg_baseline_0.5s','sg_baseline_1s','sg_baseline_2s','median_baseline_1s',
         'sg_smooth_5ms','sg_smooth_10ms','sg_smooth_20ms']
NAMES=['무처리','전체 선형 제거','국소 선형 0.1s','국소 선형 0.2s','국소 선형 0.5s',
       'SG 기준선 0.5s','SG 기준선 1s','SG 기준선 2s','중앙값 기준선 1s',
       'SG 평활 5ms','SG 평활 10ms','SG 평활 20ms']
LABEL=dict(zip(METHODS,NAMES))
plt.rcParams.update({'font.family':['DejaVu Sans','Malgun Gothic'],'axes.unicode_minus':False,
    'axes.spines.top':False,'axes.spines.right':False,'font.size':10})

def odd(sec,fs): return max(5,int(round(sec*fs))|1)
def process(x,fs,method):
    if method=='raw': return x.copy()
    if method=='linear': return detrend(x)
    if method.startswith('local_linear_'):
        sec=float(method.split('_')[-1][:-1]); n=round(sec*fs)
        out=np.empty_like(x); nfull=len(x)//n*n
        out[:nfull]=detrend(x[:nfull].reshape(-1,n),axis=1).ravel()
        if nfull<len(x): out[nfull:]=detrend(x[nfull:]) if len(x)-nfull>1 else 0
        return out
    if method=='median_baseline_1s':
        # 10 ms bin medians then 1 s running median; interpolate to original times.
        n=max(1,round(.01*fs)); count=len(x)//n
        bins=np.median(x[:count*n].reshape(count,n),axis=1)
        base=median_filter(bins,size=odd(1,fs/n),mode='nearest')
        return x-np.interp(np.arange(len(x)),np.arange(count)*n+(n-1)/2,base)
    smooth=method.startswith('sg_smooth')
    token=method.split('_')[-1]; sec=float(token[:-2])/1000 if token.endswith('ms') else float(token[:-1])
    coeff=savgol_coeffs(odd(sec,fs),2)
    base=fftconvolve(x,coeff,mode='same')
    return base if smooth else x-base

def adev(x,fs):
    # Frequency samples, fully overlapping neighboring m-sample averages.
    c=np.r_[0.,np.cumsum(x-x.mean(),dtype=np.float64)]
    ms=np.unique(np.r_[np.logspace(0,np.log10(len(x)//20),48).astype(int),
                        [round(fs*s) for s in [.01,.05,.1,.2,.5,1,2,5,10]]])
    ans=[]
    for m in ms:
        if m<1 or len(x)//m<20: continue
        dif=(c[2*m:]-2*c[m:-m]+c[:-2*m])/m
        ans.append((m/fs,np.sqrt(.5*np.mean(dif*dif)),len(dif),len(x)//m))
    return ans

def event_kernel(fs,width):
    # Negative Gaussian, stated width = FWHM; local linear background is a nuisance.
    t=np.arange(-round(3*width*fs),round(3*width*fs)+1)/fs
    template=-np.exp(-4*np.log(2)*(t/width)**2)
    basis=np.c_[np.ones(len(t)),t]
    r=template-basis@np.linalg.lstsq(basis,template,rcond=None)[0]
    return r/np.dot(r,template)

manifest=[]; datasets={}; full=[]
missing=[]
old_settings=json.loads((OUT/'settings.json').read_text()) if (OUT/'settings.json').exists() else {}
old_manifest=pd.read_csv(OUT/'input_manifest.csv').set_index('file').sha256.to_dict() if (OUT/'input_manifest.csv').exists() else {}
for p in sorted(SRC.glob('*.csv')):
    if not p.name.startswith('raw'):
        manifest.append(dict(file=p.name,bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
        continue
    fluid,mode=re.search(r'_(optiprep|di|ethanol)_(\d+)th',p.stem).groups(); mode=int(mode)
    if not (OUT/'cache'/(p.stem+'.json')).exists():
        missing.append(p.name); print('PENDING LOCKED',p.name,flush=True); continue
    meta=json.loads((OUT/'cache'/(p.stem+'.json')).read_text())
    assert meta['identity']==[p.stat().st_size,p.stat().st_mtime_ns], 'Source changed; prepare again'
    with np.load(OUT/'cache'/(p.stem+'.npz')) as d: t=d['t']; f=d['f']
    manifest.append(dict(file=p.name,bytes=p.stat().st_size,sha256=meta['sha256']))
    dt=np.diff(t)
    assert np.isfinite(t).all() and np.isfinite(f).all() and np.all(dt>0),p.name
    step=np.median(dt); gaps=int(np.sum(dt>1.5*step))
    if gaps: raise ValueError(f'{p.name}: gaps require segmented processing')
    datasets[(fluid,mode)]=(t,f,1/step)
    full.append(dict(fluid=fluid,mode=mode,source=p.name,n=len(f),duration_s=t[-1]-t[0],
        fs_from_time_hz=1/step,dt_cv=float(np.std(dt)/step),gaps=gaps,
        median_hz=np.median(f),raw_std_hz=np.std(f),raw_ptp_hz=np.ptp(f)))
    print('READ',fluid,mode,len(f),flush=True)
pd.DataFrame(manifest).to_csv(OUT/'input_manifest.csv',index=False)
pd.DataFrame(full).to_csv(OUT/'full_record_stats.csv',index=False)
(OUT/'missing_inputs.json').write_text(json.dumps(missing))
# Fixed, non-optimized common interval; additional 1 s endpoint margin for all methods.
START=10.; END=float(np.floor(min(v[0][-1] for v in datasets.values()))-1)
(OUT/'settings.json').write_text(json.dumps(dict(rho=RHO,interval_s=[START,END],
    methods=METHODS,sg_order=2,temperature='DI/ethanol 25 C assumed; OptiPrep 37 C bath, density measured at room temperature',
    ethanol_purity='assumed pure',edge_margin_s=1),indent=2),encoding='utf-8')
noise=[]; allans=[]; pulses=[]; common=[]; psds={}; trenddata={}
cached_tables=[]
if old_settings.get('interval_s')==[START,END] and all((OUT/p).exists() for p in ['noise_all_methods.csv','allan_all_methods.csv','pulse_recovery_and_thresholds.csv']):
    cached_tables=[pd.read_csv(OUT/p) for p in ['noise_all_methods.csv','allan_all_methods.csv','pulse_recovery_and_thresholds.csv']]
for (fluid,mode),(t,f,fs) in datasets.items():
    # Keep context outside evaluation interval for filters.
    idx=(t>=START-1)&(t<=END+1); tt=t[idx]; ff=f[idx]; x=ff-np.median(ff)
    select=(tt>=START)&(tt<=END)
    common.append(dict(fluid=fluid,mode=mode,f0_hz=np.median(ff[select]),source='raw median common interval'))
    pf,power=welch(x[select],fs,nperseg=min(len(x[select]),round(fs*8)),detrend='linear')
    psds[(fluid,mode)]=(pf,power)
    source=next(r['source'] for r in full if r['fluid']==fluid and r['mode']==mode)
    current_hash=next(r['sha256'] for r in manifest if r['file']==source)
    if cached_tables and old_manifest.get(source)==current_hash:
        parts=[df[(df.fluid==fluid)&(df['mode']==mode)] for df in cached_tables]
        if len(parts[0])==len(METHODS) and len(parts[2])==2*len(METHODS):
            noise.extend(parts[0].to_dict('records')); allans.extend(parts[1].to_dict('records')); pulses.extend(parts[2].to_dict('records'))
            for method in ['raw','sg_baseline_1s']:
                y=process(x,fs,method)[select]; stride=max(1,len(y)//5000)
                trenddata[(fluid,mode,method)]=(tt[select][::stride],y[::stride])
            print('REUSED VERIFIED ANALYSIS',fluid,mode,flush=True);continue
    for method in METHODS:
        yy=process(x,fs,method); y=yy[select]
        med=np.median(y); sigma=np.std(y); robust=1.4826*np.median(abs(y-med))
        block=round(fs); end=len(y)//block*block
        blockstd=np.std(y[:end].reshape(-1,block),axis=1)
        row=dict(fluid=fluid,mode=mode,method=method,std_hz=sigma,mad_sigma_hz=robust,
            p025_hz=np.quantile(y,.025),p975_hz=np.quantile(y,.975),
            local1s_std_median_hz=np.median(blockstd),local1s_std_p10_hz=np.quantile(blockstd,.1),
            local1s_std_p90_hz=np.quantile(blockstd,.9),std_ppm=sigma/np.median(ff[select])*1e6)
        noise.append(row)
        for tau,a,pairs,clusters in adev(y,fs):
            allans.append(dict(fluid=fluid,mode=mode,method=method,tau_s=tau,adev_hz=a,
                adev_fractional=a/np.median(ff[select]),overlapping_pairs=pairs,nonoverlap_clusters=clusters))
        for width in [.1,.2]:
            kernel=event_kernel(fs,width)
            amps=fftconvolve(y,kernel[::-1],mode='valid')
            # Candidate centers spaced by complete support; no independence assumed.
            sampled=amps[::max(1,round(6*width*fs))]
            sig=np.std(sampled); emp=np.quantile(abs(sampled),.99)
            # Synthetic isolated 1 Hz dip, evaluate multiple positions for block-boundary effects.
            simt=np.arange(round(8*fs))/fs; gains=[]
            for center in [3.03,3.08,3.13,3.18,3.23]:
                sim=-np.exp(-4*np.log(2)*((simt-center)/width)**2)
                sy=process(sim,fs,method); centeridx=round(center*fs); rad=len(kernel)//2
                gains.append(float(np.dot(sy[centeridx-rad:centeridx+rad+1],kernel)))
            gain=min(gains)
            pulses.append(dict(fluid=fluid,mode=mode,method=method,fwhm_s=width,
                gain_min=gain,gain_max=max(gains),background_amplitude_sigma_hz=sig,
                background_abs_p99_hz=emp,n_windows=len(sampled),
                input_3sigma_hz=3*sig/gain if gain>0 else np.nan,
                input_empirical_p99_hz=emp/gain if gain>0 else np.nan))
        if method in ['raw','sg_baseline_1s']:
            stride=max(1,len(y)//5000); trenddata[(fluid,mode,method)]=(tt[select][::stride],y[::stride])
    print('NOISE/ADEV/PULSE',fluid,mode,flush=True)
pd.DataFrame(common).to_csv(OUT/'common_frequencies.csv',index=False)
pd.DataFrame(noise).to_csv(OUT/'noise_all_methods.csv',index=False)
pd.DataFrame(allans).to_csv(OUT/'allan_all_methods.csv',index=False)
pd.DataFrame(pulses).to_csv(OUT/'pulse_recovery_and_thresholds.csv',index=False)

sweeps=[]; cachepath=OUT/'sweep_cache.json'; cache=json.loads(cachepath.read_text()) if cachepath.exists() else {}
fig,axes=plt.subplots(2,4,figsize=(16,7))
for p in sorted(SRC.glob('fpga_sweep*.csv')):
    fluid,mode=re.search(r'sweep_(\w+)_(\d+)th',p.stem).groups(); mode=int(mode)
    d=pd.read_csv(p,comment='#'); freq=d.Frequency_Hz.to_numpy(); z=d.X_counts.to_numpy()+1j*d.Y_counts.to_numpy()
    digest=hashlib.sha256(p.read_bytes()+(ROOT/'resonance_fit.py').read_bytes()).hexdigest()
    if p.name not in cache or cache[p.name]['hash']!=digest:
        fit=fit_complex_resonance(freq,z.real,z.imag,d.X_SEM_counts,d.Y_SEM_counts)
        cache[p.name]=dict(hash=digest,f0_hz=fit.f0_hz,q=fit.q,parameters=fit.parameters.tolist(),sign=fit.resonance_sign,success=fit.success)
        cachepath.write_text(json.dumps(cache,indent=2))
    r=cache[p.name]; pred=model_response(freq,r['parameters'],freq.mean(),r['sign'])
    sweeps.append(dict(fluid=fluid,mode=mode,f0_hz=r['f0_hz'],q=r['q'],source=p.name,
        complex_r2=1-sum(abs(z-pred)**2)/sum(abs(z-z.mean())**2),success=r['success']))
    scale=max(abs(z)); j=mode-4
    axes[0,j].plot(freq/1000,abs(z)/scale,'.',ms=2,alpha=.4,color=COL[fluid])
    axes[0,j].plot(freq/1000,abs(pred)/scale,color=COL[fluid],label=fluid)
    axes[1,j].plot(freq/1000,abs(z-pred)/scale,color=COL[fluid])
    print('FIT',fluid,mode,r['f0_hz'],flush=True)
for j in range(4):
    axes[0,j].set_title(f'{j+4}차'); axes[0,j].legend()
    for ax in axes[:,j]: ax.grid(alpha=.2); ax.set_xlabel('Frequency (kHz)')
axes[0,0].set_ylabel('Normalized amplitude'); axes[1,0].set_ylabel('Complex residual / maximum')
fig.tight_layout(); fig.savefig(OUT/'sweep_diagnostics.png',dpi=150); plt.close(fig)
pd.DataFrame(sweeps).to_csv(OUT/'sweep_fits.csv',index=False)
hybrid=sweeps+[dict(r,source='PLL SUBSTITUTE: ethanol mode 7') for r in common if r['fluid']=='ethanol' and r['mode']==7]
fits=[]; fitpoints=[]
for method,records in [('sweep_plus_ethanol7_pll',hybrid),('all_pll',common)]:
    for mode in range(4,8):
        rr=sorted([r for r in records if r['mode']==mode],key=lambda r:RHO[r['fluid']])
        rho=np.array([RHO[r['fluid']] for r in rr]); f0=np.array([r['f0_hz'] for r in rr])
        b,a=np.polyfit(rho,f0**-2,1); pred=(a+b*rho)**-.5
        fits.append(dict(method=method,mode=mode,a_s2=a,b_s2_per_kg_m3=b,
            n_fluids=len(rr),
            rmse_hz=np.sqrt(np.mean((pred-f0)**2)) if len(rr)>2 else np.nan,
            r2_frequency=1-sum((pred-f0)**2)/sum((f0-f0.mean())**2) if len(rr)>2 else np.nan))
        for r,p in zip(rr,pred):
            fitpoints.append(dict(method=method,mode=mode,fluid=r['fluid'],rho_kg_m3=RHO[r['fluid']],
                observed_hz=r['f0_hz'],predicted_hz=p,residual_hz=r['f0_hz']-p,
                sensitivity_hz_per_kg_m3=-.5*b*p**3,source=r['source']))
pd.DataFrame(fits).to_csv(OUT/'density_coefficients.csv',index=False)
pd.DataFrame(fitpoints).to_csv(OUT/'density_points_sensitivity.csv',index=False)
S={(r['fluid'],r['mode']):abs(r['sensitivity_hz_per_kg_m3']) for r in fitpoints if r['method']=='sweep_plus_ethanol7_pll'}
ad=pd.DataFrame(allans); nd=pd.DataFrame(noise); pu=pd.DataFrame(pulses)
ad['apparent_density_adev_kg_m3']=[r.adev_hz/S[(r.fluid,r.mode)] for r in ad.itertuples()]
# Adjacent averaging-window difference RMS = sqrt(2) ADEV, by definition.
ad['adjacent_difference_3rms_density_kg_m3']=3*np.sqrt(2)*ad.apparent_density_adev_kg_m3
nd['apparent_density_sigma_kg_m3']=[r.std_hz/S[(r.fluid,r.mode)] for r in nd.itertuples()]
pu['apparent_density_input_3sigma_kg_m3']=[r.input_3sigma_hz/S[(r.fluid,r.mode)] for r in pu.itertuples()]
ad.to_csv(OUT/'allan_all_methods.csv',index=False); nd.to_csv(OUT/'noise_all_methods.csv',index=False); pu.to_csv(OUT/'pulse_recovery_and_thresholds.csv',index=False)

for method in ['sweep_plus_ethanol7_pll','all_pll']:
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for mode,ax in zip(range(4,8),axes.flat):
        c=next(r for r in fits if r['method']==method and r['mode']==mode)
        rp=[r['rho_kg_m3'] for r in fitpoints if r['method']==method and r['mode']==mode]
        rho=np.linspace(min(rp),max(rp),200); ax.plot(rho,(c['a_s2']+c['b_s2_per_kg_m3']*rho)**-.5/1000,color='#526575')
        for r in fitpoints:
            if r['method']!=method or r['mode']!=mode: continue
            sub='SUBSTITUTE' in r['source']; ax.scatter(r['rho_kg_m3'],r['observed_hz']/1000,color=COL[r['fluid']],marker='D' if sub else 'o',s=65,label=r['fluid']+(' (PLL 대체)' if sub else ''))
        status=f"RMSE {c['rmse_hz']:.1f} Hz" if c['n_fluids']>2 else '2점 교정 · 에탄올 raw 읽기 대기'
        ax.set_title(f"{mode}차 · {status}"); ax.set_xlabel('Density (kg/m³)'); ax.set_ylabel('Frequency (kHz)'); ax.grid(alpha=.2); ax.legend(fontsize=8)
    fig.suptitle('조건 간 겉보기 밀도 교정 · '+method+'\nOptiPrep: 실온 밀도 / 37°C 수욕 측정 (내부 온도 미확인)',fontsize=14)
    fig.tight_layout(rect=[0,0,1,.92]); fig.savefig(OUT/f'density_{method}.png',dpi=160); plt.close(fig)

selected=['raw','linear','sg_baseline_1s','sg_smooth_10ms']
for group,keys in [('mode',range(4,8)),('fluid',RHO)]:
    for key in keys:
        sub=ad[ad[group]==key]; compare='fluid' if group=='mode' else 'mode'
        colors=COL if compare=='fluid' else MODCOL
        for metric,suffix,ylabel in [('adev_hz','hz','Allan deviation (Hz)'),('adev_fractional','fractional','Fractional Allan deviation'),('apparent_density_adev_kg_m3','density','Apparent density ADEV (kg/m³)')]:
            fig,axes=plt.subplots(2,2,figsize=(11,8))
            for method,ax in zip(selected,axes.flat):
                for label in sorted(sub[compare].unique()):
                    q=sub[(sub.method==method)&(sub[compare]==label)]
                    ax.loglog(q.tau_s,q[metric],color=colors[label],label=str(label),lw=1.6)
                ax.axvspan(.1,.2,color='#dddddd',alpha=.35); ax.set_title(LABEL[method]); ax.set_xlabel('Averaging time τ (s)'); ax.set_ylabel(ylabel); ax.grid(which='both',alpha=.18); ax.legend()
            fig.suptitle(f'{group} {key} · overlapping Allan deviation\n공통 구간 {START:.0f}–{END:.0f}s · 처리 후 곡선은 필터 영향 포함',fontsize=14)
            fig.tight_layout(rect=[0,0,1,.91]); fig.savefig(OUT/f'allan_{group}_{key}_{suffix}.png',dpi=145); plt.close(fig)
        ns=nd[nd[group]==key]; fig,ax=plt.subplots(figsize=(13,5))
        for label in sorted(ns[compare].unique()):
            q=ns[ns[compare]==label].set_index('method').loc[METHODS]
            ax.plot(range(len(METHODS)),q.std_hz,'o-',label=str(label),color=colors[label])
        ax.set_yscale('log'); ax.set_xticks(range(len(METHODS)),NAMES,rotation=35,ha='right'); ax.set_ylabel('Standard deviation (Hz)'); ax.grid(alpha=.2); ax.legend(); ax.set_title(f'{group} {key}: 신호처리별 노이즈 · 공통 구간')
        fig.tight_layout(); fig.savefig(OUT/f'noise_{group}_{key}.png',dpi=150); plt.close(fig)

fig,axes=plt.subplots(2,2,figsize=(12,8))
for mode,ax in zip(range(4,8),axes.flat):
    for fluid in RHO:
        if (fluid,mode) not in psds: continue
        pf,power=psds[(fluid,mode)]; valid=(pf>0)&(pf<=500)
        ax.loglog(pf[valid],np.sqrt(power[valid]),label=fluid,color=COL[fluid])
    ax.set_title(f'{mode}차'); ax.set_xlabel('Fourier frequency (Hz)'); ax.set_ylabel('ASD (Hz/√Hz)'); ax.legend(); ax.grid(alpha=.2)
fig.tight_layout(); fig.savefig(OUT/'noise_spectra.png',dpi=150); plt.close(fig)
fig,axes=plt.subplots(4,2,figsize=(13,12))
for i,mode in enumerate(range(4,8)):
    for j,method in enumerate(['raw','sg_baseline_1s']):
        for fluid in RHO:
            if (fluid,mode,method) not in trenddata: continue
            t,y=trenddata[(fluid,mode,method)]; axes[i,j].plot(t,y,label=fluid,color=COL[fluid],lw=.5)
        axes[i,j].set_title(f'{mode}차 · {LABEL[method]}'); axes[i,j].set_ylabel('Frequency deviation (Hz)'); axes[i,j].legend(fontsize=8); axes[i,j].grid(alpha=.2)
fig.tight_layout(); fig.savefig(OUT/'raw_and_residual.png',dpi=140); plt.close(fig)
summary=[]
for (fluid,mode),q in ad[ad.method=='raw'].groupby(['fluid','mode']):
    best=q.loc[q.adev_hz.idxmin()]
    row=dict(fluid=fluid,mode=mode,best_tau_s=best.tau_s,best_adev_hz=best.adev_hz,
        best_density_adev_kg_m3=best.apparent_density_adev_kg_m3,
        best_adjacent_3rms_density=best.adjacent_difference_3rms_density_kg_m3,
        sensitivity_hz_per_kg_m3=S[(fluid,mode)])
    for tau in [.1,.2,1.]:
        nearest=q.iloc[np.argmin(abs(q.tau_s-tau))]
        row[f'adev_{tau}s_hz']=nearest.adev_hz
        row[f'adjacent_3rms_density_{tau}s']=nearest.adjacent_difference_3rms_density_kg_m3
    summary.append(row)
pd.DataFrame(summary).to_csv(OUT/'resolution_summary.csv',index=False)
print('DONE',OUT,'interval',START,END,flush=True)
