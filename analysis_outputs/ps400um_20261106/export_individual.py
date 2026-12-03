from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import build_posters as b

OUT=b.OUT/'individual_graphs'
OUT.mkdir(exist_ok=True)
files=[]

def save(fig,name):
    for ext in ['png','svg']:
        p=OUT/f'{name}.{ext}'
        fig.savefig(p,dpi=300,facecolor='white')
        files.append(p)
    plt.close(fig)

for i,key in enumerate(b.C):
    for j,d in enumerate(['left','right']):
        fig,ax=plt.subplots(figsize=(9.5,6.0))
        fig.subplots_adjust(left=.12,right=.96,bottom=.23,top=.76)
        b.trace(ax,key,d,(-.9,.8))
        fig.suptitle(f'PS 400 µm · {b.D[d]} 이동 '+('(B → A)' if d=='left' else '(A → B)'),x=.12,y=.94,ha='left',fontsize=19,fontweight='bold',color='#152E42')
        fig.legend(handles=[Line2D([],[],color='#B3C0C8',lw=1,label='2 ms 평균'),Line2D([],[],color=b.C[key],lw=1.8,label='10 ms 평활'),Line2D([],[],color='#697986',ls='--',label='국소 기준선')],loc='center',bbox_to_anchor=(.54,.105),ncol=3,frameon=False,fontsize=10)
        fig.text(.12,.035,'점선: 통과 구간의 10% 경계   /   모든 대표 파형에 공통 주파수 축 적용',fontsize=9,color='#596671')
        save(fig,f'{i*2+j+1:02d}_{key}_{d}')

for j,col in enumerate(['duration_s','signed_peak_Hz']):
    fig,ax=plt.subplots(figsize=(9.5,6.8))
    fig.subplots_adjust(left=.14,right=.96,bottom=.25,top=.81)
    b.clean(ax)
    for i,key in enumerate(b.C):
        for d,offset,color in [('left',-.13,'#007D88'),('right',.13,'#C86C32')]:
            g=b.df[(b.df.condition==key)&(b.df.direction==d)]
            v=g[col].to_numpy();x=i+offset
            ax.scatter(x+np.linspace(-.042,.042,len(v)),v,s=30,color=color,alpha=.55,zorder=3)
            q1,med,q3=np.quantile(v,[.25,.5,.75])
            ax.vlines(x,q1,q3,color=color,lw=3,zorder=4)
            ax.hlines(med,x-.08,x+.08,color=color,lw=3,zorder=5)
            ax.text(x,med+(.12 if j==0 else .06),f'{med:.3f}' if j==0 else f'{med:+.3f}',ha='center',fontsize=11,color=color,weight='bold')
    ax.set_xticks(range(3),[f'{b.SHORT[k]}\n좌 {b.S[k,"left"]["n_passages"]}회 · 우 {b.S[k,"right"]["n_passages"]}회' for k in b.C])
    ax.set_xlim(-.5,2.5);ax.set_ylim((0,3.6) if j==0 else (-.99,.9))
    ax.set_ylabel('신호 통과 시간 T (s)' if j==0 else '기준선 대비 피크 변화 Δf (Hz)')
    if j==1:ax.axhline(0,color='#788A96',lw=.8,ls='--')
    fig.suptitle('통과 시간 비교' if j==0 else '주파수 변화량 비교',x=.14,y=.94,ha='left',fontsize=21,fontweight='bold',color='#152E42')
    fig.text(.14,.865,'개별 통과와 중앙값 · PS 400 µm',fontsize=12,color='#596671')
    fig.legend(handles=[Line2D([],[],marker='o',color='#007D88',ls='',label='왼쪽'),Line2D([],[],marker='o',color='#C86C32',ls='',label='오른쪽')],loc='center',bbox_to_anchor=(.54,.115),ncol=2,frameon=False)
    fig.text(.14,.045,'점: 개별 통과   /   굵은 선: 중앙값   /   세로선: 25-75 백분위',fontsize=9.5,color='#596671')
    save(fig,'07_transit_time_comparison' if j==0 else '08_frequency_shift_comparison')

with ZipFile(b.OUT/'PS400um_individual_graphs.zip','w',ZIP_DEFLATED) as archive:
    for p in files:archive.write(p,p.name)
print('\n'.join(str(p) for p in files))
