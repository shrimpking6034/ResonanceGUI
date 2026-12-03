from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from resonance_fit import fit_complex_resonance
out=ROOT/'outputs/density_calibration'
rows=json.loads((out/'sweep_fits.json').read_text(encoding='utf-8'))
checks=[]
for r in rows:
    if r['mode']>6: continue
    d=pd.read_csv(ROOT/'기본연구'/r['source'],comment='#')
    # Fixed, disclosed window: fitted center +/- one full linewidth.
    d=d[np.abs(d.Frequency_Hz-r['f0_hz'])<=r['linewidth_hz']]
    fit=fit_complex_resonance(d.Frequency_Hz,d.X_counts,d.Y_counts,d.X_SEM_counts,d.Y_SEM_counts)
    checks.append(dict(mode=r['mode'],fluid=r['fluid'],full_f0_hz=r['f0_hz'],
        local_f0_hz=fit.f0_hz,range_shift_hz=fit.f0_hz-r['f0_hz']))
    print(checks[-1],flush=True)
pd.DataFrame(checks).to_csv(out/'fit_range_check.csv',index=False)
