"""Density calibration by mode, keeping sweep resonance and PLL separate."""
from pathlib import Path
import sys, re, json, hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from resonance_fit import fit_complex_resonance, model_response
OUT=ROOT/'outputs/density_three_fluids'
OUT.mkdir(parents=True,exist_ok=True)
RHO={'ethanol':785.2,'di':997.047,'optiprep':1125.}
LABEL={'ethanol':'Ethanol (pure, 25°C)','di':'DI water (25°C)','optiprep':'35% OptiPrep (measured, 25°C)'}
COLOR={'ethanol':'#8c54b5','di':'#277cba','optiprep':'#dc832e'}
cache_path=OUT/'sweep_cache.json'
cache=json.loads(cache_path.read_text()) if cache_path.exists() else {}
rows=[]; curves={}
for path in sorted((ROOT/'기본연구').glob('fpga_sweep_*.csv')):
    fluid,mode=re.search(r'sweep_(\w+)_(\d+)th',path.stem).groups(); mode=int(mode)
    digest=hashlib.sha256(path.read_bytes()+ (ROOT/'resonance_fit.py').read_bytes()).hexdigest()
    d=pd.read_csv(path,comment='#')
    f,x,y=[d[k].to_numpy() for k in ['Frequency_Hz','X_counts','Y_counts']]
    if path.name not in cache or cache[path.name]['sha256']!=digest:
        fit=fit_complex_resonance(f,x,y,d.X_SEM_counts,d.Y_SEM_counts)
        pred=model_response(f,fit.parameters,f.mean(),fit.resonance_sign)
        z=x+1j*y
        cache[path.name]=dict(source=path.name,fluid=fluid,mode=mode,sha256=digest,
            f0_hz=fit.f0_hz,q=fit.q,success=fit.success,parameters=fit.parameters.tolist(),
            sign=fit.resonance_sign,complex_r2=float(1-np.sum(abs(z-pred)**2)/np.sum(abs(z-z.mean())**2)),
            peak_sample_hz=float(f[np.argmax(abs(z))]))
        cache_path.write_text(json.dumps(cache,indent=2),encoding='utf-8')
    row=cache[path.name].copy(); row['rho_kg_m3']=RHO[fluid]; rows.append(row)
    curves[(fluid,mode)]=(f,x+1j*y,model_response(f,row['parameters'],f.mean(),row['sign']))
    print('sweep',fluid,mode,round(row['f0_hz'],3),round(row['complex_r2'],5),flush=True)
pd.DataFrame([{k:v for k,v in r.items() if k!='parameters'} for r in rows]).to_csv(OUT/'sweep_resonances.csv',index=False)

raw=[]
for path in sorted((ROOT/'기본연구').glob('raw*.csv')):
    match=re.search(r'_(optiprep|di|ethanol)_(\d+)th',path.stem)
    if not match: continue
    fluid,mode=match.groups()
    d=pd.read_csv(path,comment='#',usecols=['Time_s','Frequency_Hz'])
    good=np.isfinite(d.Frequency_Hz)
    f=d.Frequency_Hz[good].to_numpy()
    raw.append(dict(source=path.name,fluid=fluid,mode=int(mode),rho_kg_m3=RHO[fluid],
        f0_hz=float(np.median(f)),raw_std_hz=float(np.std(f)),n=len(f),
        duration_s=float(d.Time_s.iloc[-1]-d.Time_s.iloc[0])))
pd.DataFrame(raw).to_csv(OUT/'pll_medians.csv',index=False)

def calibrate(records,method):
    result=[]; points=[]
    for mode in sorted(set(r['mode'] for r in records)):
        rr=sorted([r for r in records if r['mode']==mode],key=lambda r:r['rho_kg_m3'])
        if len(rr)<2: continue
        rho=np.array([r['rho_kg_m3'] for r in rr]); f=np.array([r['f0_hz'] for r in rr])
        # Equal weight per fluid; fit inverse-square values, not their rounded display.
        b,a=np.polyfit(rho,1/f**2,1)
        pred=1/np.sqrt(a+b*rho)
        r2=1-np.sum((f-pred)**2)/np.sum((f-f.mean())**2) if len(rr)>2 else np.nan
        item=dict(method=method,mode=mode,n_fluids=len(rr),a_s2=float(a),b_s2_per_kg_m3=float(b),
            sensitivity_at_di_hz_per_kg_m3=float(-.5*b*(a+b*RHO['di'])**-1.5),
            rmse_hz=float(np.sqrt(np.mean((f-pred)**2))),r2_frequency=float(r2),
            max_abs_residual_hz=float(np.max(abs(f-pred))))
        result.append(item)
        for r,p in zip(rr,pred): points.append(dict(method=method,mode=mode,fluid=r['fluid'],
            rho_kg_m3=r['rho_kg_m3'],observed_hz=r['f0_hz'],predicted_hz=float(p),residual_hz=float(r['f0_hz']-p)))
    return result,points

fits,points=calibrate(rows,'complex_sweep')
pll,pllpoints=calibrate(raw,'pll_median')
pd.DataFrame(fits+pll).to_csv(OUT/'density_fit_coefficients.csv',index=False)
pd.DataFrame(points+pllpoints).to_csv(OUT/'density_fit_residuals.csv',index=False)
plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False})
def draw_calibration(coeff,pts,name,title):
    fig,axes=plt.subplots(2,2,figsize=(12,9))
    for ax,c in zip(axes.flat,coeff):
        pp=[p for p in pts if p['mode']==c['mode']]
        rho=np.linspace(min(p['rho_kg_m3'] for p in pp),max(p['rho_kg_m3'] for p in pp),200)
        ax.plot(rho,1/np.sqrt(c['a_s2']+c['b_s2_per_kg_m3']*rho)/1000,color='#53697c')
        for p in pp:
            ax.scatter(p['rho_kg_m3'],p['observed_hz']/1000,color=COLOR[p['fluid']],s=65,zorder=3,label=LABEL[p['fluid']])
            ax.annotate(f"{p['observed_hz']:.1f} Hz",(p['rho_kg_m3'],p['observed_hz']/1000),xytext=(0,10),textcoords='offset points',ha='center',fontsize=9)
        status=f"3점 회귀 · RMSE {c['rmse_hz']:.1f} Hz" if c['n_fluids']>2 else '2점 교정 · 에탄올 스윕 없음'
        ax.set_title(f"{c['mode']}차 | {status}")
        ax.set_xlabel('Density (kg/m³)'); ax.set_ylabel('Frequency (kHz)'); ax.grid(alpha=.2); ax.margins(x=.2,y=.3)
        ax.ticklabel_format(axis='y',useOffset=False)
    handles,labels=axes.flat[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=3,fontsize=9)
    fig.suptitle(title+'\n25°C · 1/f² = a + bρ · 유체당 동일 가중치',fontsize=16)
    fig.tight_layout(rect=[0,.055,1,.925]); fig.savefig(OUT/name,dpi=160); plt.close(fig)
draw_calibration(fits,points,'density_sweep_fit.png','차수별 밀도–공진주파수: 스윕 피팅 (잠정)')
draw_calibration(pll,pllpoints,'density_pll_fit.png','보조 비교: 밀도–PLL 중앙값 (스윕과 별도)')
fig,axes=plt.subplots(2,4,figsize=(16,7))
for j,n in enumerate([4,5,6,7]):
    for fluid in RHO:
        if (fluid,n) not in curves: continue
        f,z,p=curves[(fluid,n)]; scale=max(abs(z))
        axes[0,j].plot(f/1000,abs(z)/scale,'.',ms=2,alpha=.5,color=COLOR[fluid])
        axes[0,j].plot(f/1000,abs(p)/scale,color=COLOR[fluid],label=fluid)
        axes[1,j].plot(f/1000,abs(z-p)/scale,color=COLOR[fluid])
    axes[0,j].set_title(f'{n}차'); axes[0,j].legend()
    for ax in axes[:,j]: ax.set_xlabel('Frequency (kHz)'); ax.grid(alpha=.2)
axes[0,0].set_ylabel('Normalized amplitude'); axes[1,0].set_ylabel('Normalized complex residual')
fig.tight_layout(); fig.savefig(OUT/'sweep_fit_diagnostics.png',dpi=150); plt.close(fig)
print(json.dumps(fits+pll,indent=2),flush=True)
