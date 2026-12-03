from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import json,re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.text import Text
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, ScalarFormatter

W=Path(__file__).resolve().parent
OUT=W.parents[1]/'output/pdf/ps400um_20261106/raw_english_graphs'
manifest=json.loads((OUT/'raw_data_manifest.json').read_text(encoding='utf-8'))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.labelsize':13,
                    'axes.titlesize':16,'xtick.labelsize':11,'ytick.labelsize':11,
                    'axes.spines.top':False,'axes.spines.right':False,
                    'path.simplify':False,'agg.path.chunksize':0,'svg.fonttype':'none',
                    'axes.unicode_minus':False,'figure.facecolor':'white','savefig.facecolor':'white'})
N={'old8':'Old tube, mode 8','new8':'New tube, mode 8','new10':'New tube, mode 10'}
D={'left':'Leftward','right':'Rightward'}
C={'old8':'#53718C','new8':'#007D88','new10':'#C86C32'}
data={}
for r in manifest:
    z=np.load(W/f'{r["name"]}_selected.npz')
    data[r['condition'],r['direction']]=(z['t'],z['y'])

files=[]
def draw(ax,key,d,title):
    t,y=data[key,d]
    line,=ax.plot(t,y,lw=.65,color=C[key],label='Raw frequency')
    # Verify each plotted point is exactly the independently extracted raw sample.
    assert np.array_equal(line.get_xdata(),t)
    assert np.array_equal(line.get_ydata(),y)
    ax.set(xlabel='Time (s)',ylabel='Frequency (Hz)',title=title,xlim=(t[0],t[-1]))
    ax.margins(y=.10)
    ax.grid(False)
    ax.spines[['left','bottom']].set_color('#75838D')
    ax.tick_params(color='#75838D')
    ax.ticklabel_format(axis='both',useOffset=False,style='plain')
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.legend(loc='best',frameon=False,fontsize=11)

def save(fig,name):
    assert all(not ax.texts for ax in fig.axes)
    assert not any(re.search('[\uac00-\ud7a3\u1100-\u11ff\u3130-\u318f]',x.get_text()) for x in fig.findobj(Text))
    for ext in ['png','svg']:
        p=OUT/f'{name}.{ext}'
        fig.savefig(p,dpi=300,facecolor='white')
        files.append(p)
    plt.close(fig)

for r in manifest:
    k,d=r['condition'],r['direction']
    fig,ax=plt.subplots(figsize=(9.5,5.8))
    fig.subplots_adjust(left=.17,right=.97,bottom=.17,top=.86)
    draw(ax,k,d,f'{N[k]} - {D[d]}')
    save(fig,r['name'])

for keys,title,name in [
    (['old8','new8'],'PS 400 µm: Tube comparison (mode 8)','07_tube_comparison_raw'),
    (['new8','new10'],'PS 400 µm: Mode comparison (new tube)','08_mode_comparison_raw')]:
    fig,axs=plt.subplots(2,2,figsize=(14.5,9))
    fig.subplots_adjust(left=.105,right=.98,bottom=.10,top=.86,wspace=.37,hspace=.49)
    for i,k in enumerate(keys):
        for j,d in enumerate(D):draw(axs[i,j],k,d,f'{N[k]} - {D[d]}')
    fig.suptitle(title,fontsize=20,y=.965)
    save(fig,name)

(OUT/'README.txt').write_text(
    'PS 400 um raw particle passage waveforms\n\n'
    'Six individual waveforms and two comparison figures, saved as 300 dpi PNG and SVG.\n'
    'CSV files contain the exact original numeric Time_s and Frequency_Hz samples within each plotted window.\n'
    'No averaging, smoothing, filtering, baseline subtraction, time shifting, or sample decimation is applied.\n'
    'All samples are plotted; Matplotlib path simplification is disabled.\n'
    'The sampling interval is 80 us (12,500 Hz). Axes show original recording time and absolute frequency.\n'
    'The same representative passage selections as before are retained. Those selections used the previous analysis.\n'
    'The transit-time and frequency-shift statistical figures remain derived analytical results and are not included in this raw-waveform package.\n'
    'See raw_data_manifest.json for source filenames, time ranges, and sample counts.\n',encoding='utf-8')
files+=list(OUT.glob('*.csv'))+[OUT/'raw_data_manifest.json',OUT/'README.txt']
with ZipFile(OUT.parent/'PS400um_Raw_English_graphs_and_data.zip','w',ZIP_DEFLATED) as z:
    for p in files:z.write(p,p.name)
print('Saved 8 raw waveform figures, 6 raw CSVs, and ZIP:',OUT)
