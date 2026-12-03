from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import json,re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.text import Text
from matplotlib.ticker import MaxNLocator

W=Path(__file__).resolve().parent
OUT=W.parents[1]/'output/pdf/ps400um_20261106/full_raw_graphs'
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.labelsize':13,
 'axes.titlesize':16,'xtick.labelsize':11,'ytick.labelsize':11,
 'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False,
 'path.simplify':False,'agg.path.chunksize':25000,
 'figure.facecolor':'white','savefig.facecolor':'white'})
N={'old8':'Old tube, mode 8','new8':'New tube, mode 8','new10':'New tube, mode 10'}
C={'old8':'#53718C','new8':'#007D88','new10':'#C86C32'}
data={};manifest=[];files=[]
for key in N:
    z=np.load(W/f'{key}_raw.npz')
    t,y=z['t'],z['y']
    meta=json.loads((W/f'{key}_metadata.json').read_text(encoding='utf-8'))
    assert len(t)==len(y)==meta['n']
    assert np.isfinite(t).all() and np.isfinite(y).all()
    assert abs((t[-1]-t[0])-meta['duration_s'])<1e-9
    data[key]=(t,y)
    manifest.append({'condition':key,'source_file':meta['file'],'samples_plotted':len(t),
        'start_Time_s':float(t[0]),'end_Time_s':float(t[-1]),
        'processing':'None. All original Time_s and Frequency_Hz samples; no averaging, smoothing, baseline subtraction, time shifting, or decimation.'})

def draw(ax,key):
    t,y=data[key]
    line,=ax.plot(t,y,color=C[key],lw=.5,label='Raw frequency')
    assert len(line.get_xdata())==len(t)
    assert np.array_equal(line.get_xdata(),t) and np.array_equal(line.get_ydata(),y)
    ax.set(xlim=(t[0],t[-1]),xlabel='Time (s)',ylabel='Frequency (Hz)',title=N[key]+' - Full recording')
    ax.margins(y=.10)
    ax.grid(False)
    ax.ticklabel_format(axis='both',useOffset=False,style='plain')
    ax.xaxis.set_major_locator(MaxNLocator(nbins=8))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.spines[['bottom','left']].set_color('#75838D')
    ax.tick_params(color='#75838D')
    ax.legend(loc='upper right',frameon=False,fontsize=11)

def save(fig,name):
    assert all(not ax.texts for ax in fig.axes)
    assert not any(re.search('[\uac00-\ud7a3]',x.get_text()) for x in fig.findobj(Text))
    p=OUT/(name+'.png')
    fig.savefig(p,dpi=300)
    files.append(p)
    plt.close(fig)
    print('Saved',p.name,flush=True)

for i,key in enumerate(N):
    fig,ax=plt.subplots(figsize=(14,5.4))
    fig.subplots_adjust(left=.12,right=.98,bottom=.17,top=.86)
    draw(ax,key)
    save(fig,f'{i+1:02d}_{key}_full_raw')

fig,axs=plt.subplots(3,1,figsize=(14,12.5))
fig.subplots_adjust(left=.12,right=.98,bottom=.065,top=.95,hspace=.57)
for ax,key in zip(axs,N):draw(ax,key)
save(fig,'04_all_three_full_raw')

(OUT/'full_raw_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
files.append(OUT/'full_raw_manifest.json')
with ZipFile(OUT.parent/'PS400um_Full_Raw_English_graphs.zip','w',ZIP_DEFLATED) as z:
    for p in files:z.write(p,p.name)
print('Complete:',sum(r['samples_plotted'] for r in manifest),'original raw samples.')
