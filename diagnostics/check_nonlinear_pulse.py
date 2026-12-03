"""Actual-background injections for the nonlinear median baseline method."""
from pathlib import Path
import ast
import numpy as np
import pandas as pd
from scipy.signal import fftconvolve,savgol_coeffs,detrend
from scipy.ndimage import median_filter
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/current_fluid_analysis'
tree=ast.parse((ROOT/'diagnostics/analyze_current_fluids.py').read_text(encoding='utf-8'))
exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef)],type_ignores=[]),'functions','exec'))
full=pd.read_csv(OUT/'full_record_stats.csv');pulse=pd.read_csv(OUT/'pulse_recovery_and_thresholds.csv')
results=[]
for r in full.itertuples():
    with np.load(OUT/'cache'/(Path(r.source).stem+'.npz')) as data: f=data['f'];t=data['t']
    fs=r.fs_from_time_hz;length=round(fs*8);simt=np.arange(length)/fs
    for width in [.1,.2]:
        kernel=event_kernel(fs,width);rad=len(kernel)//2;gains=[]
        for start_s,center in zip([20,70,120,200,290],[3.03,3.08,3.13,3.18,3.23]):
            start=np.searchsorted(t,start_s);base=f[start:start+length].copy();base-=base.mean()
            py=process(base,fs,'median_baseline_1s');k=round(center*fs)
            for amplitude in [.01,.1,1.]:
                pulse_in=-amplitude*np.exp(-4*np.log(2)*((simt-center)/width)**2)
                delta=process(base+pulse_in,fs,'median_baseline_1s')-py
                gain=np.dot(delta[k-rad:k+rad+1],kernel)/amplitude;gains.append(gain)
                results.append(dict(fluid=r.fluid,mode=r.mode,fwhm_s=width,background_start_s=start_s,input_hz=amplitude,gain=gain))
        idx=(pulse.fluid==r.fluid)&(pulse['mode']==r.mode)&(pulse.fwhm_s==width)&(pulse.method=='median_baseline_1s')
        old=pulse.loc[idx].iloc[0];newgain=min(gains)
        pulse.loc[idx,'gain_min']=newgain;pulse.loc[idx,'gain_max']=max(gains)
        ratio=old.gain_min/newgain if newgain>0 else np.nan
        for col in ['input_3sigma_hz','input_empirical_p99_hz','apparent_density_input_3sigma_kg_m3']:
            pulse.loc[idx,col]=old[col]*ratio
pulse.to_csv(OUT/'pulse_recovery_and_thresholds.csv',index=False)
pd.DataFrame(results).to_csv(OUT/'median_actual_background_injections.csv',index=False)
print('Actual-background median injections:',len(results))
