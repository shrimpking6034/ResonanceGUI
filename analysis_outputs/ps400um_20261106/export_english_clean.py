from zipfile import ZipFile, ZIP_DEFLATED
import re
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.text import Text
import build_posters as b

OUT=b.OUT/'english_clean_graphs'
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,
                    'axes.labelsize':13,'axes.titlesize':16,
                    'xtick.labelsize':11,'ytick.labelsize':11,
                    'mathtext.fontset':'dejavusans'})
N={'old8':'Old tube, mode 8','new8':'New tube, mode 8','new10':'New tube, mode 10'}
D={'left':'Leftward','right':'Rightward'}
files=[]

def clean(ax):
    ax.grid(False)
    ax.spines[['top','right']].set_visible(False)
    ax.spines[['bottom','left']].set_color('#75838D')
    ax.tick_params(color='#75838D')

def wave(ax,key,direction,title,ylim=(-.9,.8)):
    row=b.df[(b.df.condition==key)&(b.df.direction==direction)&b.df.representative].iloc[0]
    t,y,ys=b.data[key]
    mid=(row.seed_start_s+row.seed_end_s)/2
    baseline=row.baseline_Hz+row.baseline_slope_Hz_per_s*(t-mid)
    x=t-row.start_s
    lim=(-.24,3.40) if direction=='left' else (-.18,1.18)
    m=(x>=lim[0])&(x<=lim[1])
    ax.plot(x[m],(y-baseline)[m],color='#B3C0C8',alpha=.7,lw=.9,label='2 ms mean')
    ax.plot(x[m],(ys-baseline)[m],color=b.C[key],lw=1.8,label='10 ms smoothed')
    ax.axhline(0,color='#697986',ls='--',lw=.9,label='Local baseline')
    ax.set(xlim=lim,ylim=ylim,xlabel='Time from signal onset (s)',ylabel='Frequency shift, $\\Delta f$ (Hz)',title=title)
    clean(ax)

def wave_legend(fig):
    fig.legend(handles=[Line2D([],[],color='#B3C0C8',lw=1,label='2 ms mean'),
                        Line2D([],[],color='#344653',lw=1.8,label='10 ms smoothed'),
                        Line2D([],[],color='#697986',lw=.9,ls='--',label='Local baseline')],
               loc='lower center',bbox_to_anchor=(.54,.025),ncol=3,frameon=False,fontsize=11)

def save(fig,name):
    # Only titles, axis labels/tick labels, and legends may contain text.
    assert all(not ax.texts for ax in fig.axes)
    assert not any(re.search('[\uac00-\ud7a3\u1100-\u11ff\u3130-\u318f]',t.get_text()) for t in fig.findobj(Text))
    for ext in ['png','svg']:
        p=OUT/f'{name}.{ext}'
        fig.savefig(p,dpi=300,facecolor='white')
        files.append(p)
    plt.close(fig)

for i,key in enumerate(N):
    for j,d in enumerate(D):
        fig,ax=plt.subplots(figsize=(9.5,5.8))
        fig.subplots_adjust(left=.13,right=.97,bottom=.23,top=.86)
        wave(ax,key,d,f'{N[key]} - {D[d]}')
        wave_legend(fig)
        save(fig,f'{i*2+j+1:02d}_{key}_{d}')

def quant(ax,col):
    for i,key in enumerate(N):
        for d,offset,color in [('left',-.13,'#007D88'),('right',.13,'#C86C32')]:
            v=b.df[(b.df.condition==key)&(b.df.direction==d)][col].to_numpy()
            x=i+offset
            ax.scatter(x+np.linspace(-.042,.042,len(v)),v,s=30,color=color,alpha=.55,zorder=3)
            q1,med,q3=np.quantile(v,[.25,.5,.75])
            ax.vlines(x,q1,q3,color=color,lw=3,zorder=4)
            ax.hlines(med,x-.08,x+.08,color=color,lw=3,zorder=5)
    ax.set_xticks(range(3),['Old tube\nMode 8','New tube\nMode 8','New tube\nMode 10'])
    ax.set_xlim(-.5,2.5)
    ax.set_xlabel('Experimental condition')
    if col=='duration_s':
        ax.set(ylim=(0,3.6),ylabel='Signal transit time (s)',title='Transit time comparison')
    else:
        ax.set(ylim=(-.99,.9),ylabel='Peak frequency shift, $\\Delta f$ (Hz)',title='Frequency shift comparison')
        ax.axhline(0,color='#788A96',lw=.8,ls='--')
    clean(ax)

def quant_legend(fig):
    fig.legend(handles=[Line2D([],[],marker='o',color='#007D88',ls='',label='Leftward'),
                        Line2D([],[],marker='o',color='#C86C32',ls='',label='Rightward')],
               loc='lower center',bbox_to_anchor=(.54,.025),ncol=2,frameon=False)

for i,col in enumerate(['duration_s','signed_peak_Hz']):
    fig,ax=plt.subplots(figsize=(9.5,6.5))
    fig.subplots_adjust(left=.14,right=.97,bottom=.29,top=.87)
    quant(ax,col);quant_legend(fig)
    save(fig,'07_transit_time_comparison' if i==0 else '08_frequency_shift_comparison')

for keys,title,name,ylim in [
    (['old8','new8'],'PS 400 µm: Tube comparison (mode 8)','09_tube_comparison',(-.22,.75)),
    (['new8','new10'],'PS 400 µm: Mode comparison (new tube)','10_mode_comparison',(-.9,.8))]:
    fig,axs=plt.subplots(2,2,figsize=(14,9))
    fig.subplots_adjust(left=.08,right=.98,bottom=.14,top=.86,wspace=.24,hspace=.52)
    for i,k in enumerate(keys):
        for j,d in enumerate(D):wave(axs[i,j],k,d,f'{N[k]} - {D[d]}',ylim)
    fig.suptitle(title,fontsize=20,y=.965)
    wave_legend(fig)
    save(fig,name)

fig,axs=plt.subplots(1,2,figsize=(14,6.2))
fig.subplots_adjust(left=.075,right=.98,bottom=.29,top=.84,wspace=.26)
quant(axs[0],'duration_s');quant(axs[1],'signed_peak_Hz')
quant_legend(fig)
save(fig,'11_quantitative_comparison')

with ZipFile(b.OUT/'PS400um_English_clean_graphs.zip','w',ZIP_DEFLATED) as z:
    for p in files:z.write(p,p.name)
print(f'Saved {len(files)//2} graphs as PNG and SVG: {OUT}')
