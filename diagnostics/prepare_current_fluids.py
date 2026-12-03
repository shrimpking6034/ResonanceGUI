"""Read unlocked inputs and cache sweep fits while a source file is busy."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from resonance_fit import fit_complex_resonance
src=ROOT/'기본연구';out=ROOT/'outputs/current_fluid_analysis';work=out/'cache';work.mkdir(parents=True,exist_ok=True)
for p in sorted(src.glob('raw*.csv')):
    dest=work/(p.stem+'.npz');meta=work/(p.stem+'.json')
    stat=p.stat();identity=[stat.st_size,stat.st_mtime_ns]
    if meta.exists() and dest.exists() and json.loads(meta.read_text())['identity']==identity: continue
    try:
        with p.open('rb') as stream:
            h=hashlib.sha256()
            for block in iter(lambda:stream.read(1048576),b''): h.update(block)
        d=pd.read_csv(p,comment='#',usecols=['Time_s','Frequency_Hz'])
    except PermissionError:
        print('LOCKED',p.name,flush=True);continue
    assert [p.stat().st_size,p.stat().st_mtime_ns]==identity,'Input changed during read'
    np.savez(dest,t=d.Time_s.to_numpy(),f=d.Frequency_Hz.to_numpy())
    meta.write_text(json.dumps(dict(identity=identity,sha256=h.hexdigest())))
    print('READY',p.name,flush=True)
cp=out/'sweep_cache.json';cache=json.loads(cp.read_text()) if cp.exists() else {}
for p in sorted(src.glob('fpga_sweep*.csv')):
    digest=hashlib.sha256(p.read_bytes()+(ROOT/'resonance_fit.py').read_bytes()).hexdigest()
    if p.name in cache and cache[p.name]['hash']==digest:continue
    d=pd.read_csv(p,comment='#');fit=fit_complex_resonance(d.Frequency_Hz,d.X_counts,d.Y_counts,d.X_SEM_counts,d.Y_SEM_counts)
    cache[p.name]=dict(hash=digest,f0_hz=fit.f0_hz,q=fit.q,parameters=fit.parameters.tolist(),sign=fit.resonance_sign,success=fit.success)
    cp.write_text(json.dumps(cache,indent=2));print('FIT READY',p.name,fit.f0_hz,flush=True)
