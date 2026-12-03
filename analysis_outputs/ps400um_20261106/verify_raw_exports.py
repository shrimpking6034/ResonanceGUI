from pathlib import Path
from zipfile import ZipFile
import json
import numpy as np
import pandas as pd
W=Path(__file__).resolve().parent
O=W.parents[1]/'output/pdf/ps400um_20261106/raw_english_graphs'
manifest=json.loads((O/'raw_data_manifest.json').read_text())
total=0
for r in manifest:
    z=np.load(W/f'{r["name"]}_selected.npz')
    df=pd.read_csv(O/f'{r["name"]}.csv',float_precision='round_trip')
    assert np.array_equal(df.Time_s.to_numpy(),z['t'])
    assert np.array_equal(df.Frequency_Hz.to_numpy(),z['y'])
    total+=len(df)
with ZipFile(O.parent/'PS400um_Raw_English_graphs_and_data.zip') as z:
    assert z.testzip() is None
    print('CSV files:',len(manifest),'Raw samples:',total,'ZIP files:',len(z.namelist()))
