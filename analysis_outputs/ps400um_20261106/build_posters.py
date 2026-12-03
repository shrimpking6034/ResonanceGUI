from pathlib import Path
import json, shutil
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib import font_manager

WORK=Path(__file__).resolve().parent
ROOT=WORK.parents[1]
OUT=ROOT/'output/pdf/ps400um_20261106'
OUT.mkdir(parents=True,exist_ok=True)
font_manager.fontManager.addfont('C:/Windows/Fonts/malgun.ttf')
font_manager.fontManager.addfont('C:/Windows/Fonts/malgunbd.ttf')
plt.rcParams.update({'font.family':'Malgun Gothic','font.size':12,'axes.unicode_minus':False,
 'axes.spines.top':False,'axes.spines.right':False,'axes.labelsize':12,'axes.titlesize':14,
 'xtick.labelsize':11,'ytick.labelsize':11,'pdf.fonttype':42,'svg.fonttype':'none',
 'figure.facecolor':'white','savefig.facecolor':'white'})
C={'old8':'#53718C','new8':'#007D88','new10':'#C86C32'}
N={'old8':'기존 금속관 · 8차','new8':'신규 금속관 · 8차','new10':'신규 금속관 · 10차'}
SHORT={'old8':'기존 관 8차','new8':'신규 관 8차','new10':'신규 관 10차'}
D={'left':'왼쪽','right':'오른쪽'}
df=pd.read_csv(WORK/'event_metrics.csv')
summ=json.loads((WORK/'summary.json').read_text(encoding='utf-8'))
S={(r['condition'],r['direction']):r for r in summ}
data={}
for key in C:
 z=np.load(WORK/f'{key}_2ms.npz');data[key]=(z['t'],z['y'],savgol_filter(z['y'],5,2))

def frame(title,subtitle,page):
 fig=plt.figure(figsize=(16.54,11.69))
 fig.add_artist(Rectangle((0,.905),1,.095,transform=fig.transFigure,facecolor='#152E42',edgecolor='none'))
 fig.text(.045,.953,title,color='white',weight='bold',fontsize=26,va='center')
 fig.text(.046,.919,subtitle,color='#DCE5EC',fontsize=11.5,va='center')
 fig.text(.045,.026,'PS 400 µm   /   측정 2026.11.06   /   주파수 추적 신호 분석',fontsize=9,color='#596671')
 fig.text(.96,.026,f'{page:02d} / 04',fontsize=9,color='#596671',ha='right')
 return fig

def clean(ax):
 ax.grid(axis='y',alpha=.12);ax.spines[['left','bottom']].set_color('#9BAAB4')
 ax.tick_params(color='#9BAAB4');ax.set_axisbelow(True)

def trace(ax,key,direction,ylim):
 row=df[(df.condition==key)&(df.direction==direction)&df.representative].iloc[0]
 t,y,ys=data[key];mid=(row.seed_start_s+row.seed_end_s)/2
 base=row.baseline_Hz+row.baseline_slope_Hz_per_s*(t-mid)
 x=t-row.start_s
 lim=(-.24,3.40) if direction=='left' else (-.18,1.18)
 m=(x>=lim[0])&(x<=lim[1])
 ax.plot(x[m],(y-base)[m],color='#B3C0C8',alpha=.7,lw=.8,zorder=2)
 ax.plot(x[m],(ys-base)[m],color=C[key],lw=1.6,zorder=3)
 ax.axhline(0,color='#697986',ls=(0,(4,3)),lw=.9)
 ax.axvline(0,color='#8A99A5',lw=.8,ls=':');ax.axvline(row.duration_s,color='#8A99A5',lw=.8,ls=':')
 ax.set_xlim(lim);ax.set_ylim(ylim);clean(ax)
 ax.set_title(N[key],loc='left',fontweight='bold',color=C[key],pad=10)
 ax.text(1,1.035,f'대표 통과: T {row.duration_s:.3f} s   |   Δf {row.signed_peak_Hz:+.3f} Hz',transform=ax.transAxes,ha='right',fontsize=10,color='#344653')
 ax.set_xlabel('신호 시작 기준 시간 (s)')
 ax.set_ylabel('기준선 대비 Δf (Hz)')
 ax.text(.99,.04,f'원본 시간 {row.start_s:.3f}-{row.end_s:.3f} s',transform=ax.transAxes,ha='right',fontsize=9,color='#596671')
 return row

def compact_table(fig,keys,y=.12):
 ax=fig.add_axes([.05,y,.90,.115]);ax.axis('off')
 header=['조건','왼쪽 T (s)','오른쪽 T (s)','왼쪽 Δf (Hz)','오른쪽 Δf (Hz)']
 rows=[]
 for key in keys:
  l=S[key,'left'];r=S[key,'right']
  rows.append([SHORT[key],f'{l["duration_s_median"]:.3f} (n={l["n_passages"]})',f'{r["duration_s_median"]:.3f} (n={r["n_passages"]})',f'{l["signed_peak_Hz_median"]:+.3f}',f'{r["signed_peak_Hz_median"]:+.3f}'])
 table=ax.table(cellText=rows,colLabels=header,cellLoc='center',bbox=[0,0,1,1],colWidths=[.24,.20,.20,.18,.18]);table.auto_set_font_size(False);table.set_fontsize(11)
 for (i,j),cell in table.get_celld().items():
  cell.set_edgecolor('white');cell.set_linewidth(2)
  if i==0:cell.set_facecolor('#E4EBEF');cell.set_text_props(weight='bold',color='#233E50')
  else:cell.set_facecolor('#F4F7F8');cell.set_text_props(color='#243F51')
 fig.text(.05,y-.018,'표: 전체 통과의 중앙값. n은 통과 횟수이며, 위 대표 파형 1회의 값과 구분됩니다.',fontsize=9.5,color='#596671')

def poster(keys,mode_compare,page):
 title='PS 400 µm 입자의 모드별 응답' if mode_compare else 'PS 400 µm 입자의 금속관별 응답'
 sub='신규 금속관의 8차·10차 모드 비교' if mode_compare else '8차 모드에서 기존 금속관과 신규 금속관 비교'
 fig=frame(title,sub+'   /   이동 방향별 대표 통과 신호   /   같은 방향의 그래프는 공통 축',page)
 gs=fig.add_gridspec(2,2,left=.065,right=.965,bottom=.325,top=.805,hspace=.62,wspace=.21)
 for j,d in enumerate(['left','right']):
  x=.065 if j==0 else .555
  fig.text(x,.862,('왼쪽 이동   B → A' if j==0 else '오른쪽 이동   A → B'),fontsize=18,fontweight='bold',color='#152E42')
  fig.text(x,.835,('B 압력 명령 > A 압력 명령' if j==0 else 'A 압력 명령 > B 압력 명령'),fontsize=10.5,color='#596671')
  for i,key in enumerate(keys):trace(fig.add_subplot(gs[i,j]),key,d,(-.90,.57) if mode_compare else (-.22,.75))
 fig.legend(handles=[Line2D([],[],color='#B3C0C8',lw=1,label='2 ms 평균'),Line2D([],[],color='#344653',lw=1.8,label='10 ms Savitzky-Golay'),Line2D([],[],color='#697986',ls='--',label='국소 선형 기준선 (0 Hz)')],loc='center',bbox_to_anchor=(.51,.274),ncol=3,frameon=False,fontsize=10)
 compact_table(fig,keys)
 if mode_compare:
  msg='8차: 주파수 상승   /   10차: 주파수 하강. 두 방향에서 응답 부호가 바뀝니다.'
  note='오른쪽 압력 명령 차이: 8차 0.04 V, 10차 0.02 V. 모드와 유동 조건이 함께 달라졌습니다.'
 else:
  msg='금속관 교체 후에도 8차의 상승 응답이 유지됩니다. 신규 관에서는 상승 폭이 줄었습니다.'
  note='통과 시간 T: 기준선 보정 응답이 피크의 10%를 처음·마지막으로 지나는 시각 차이. 봉우리 사이 구간 포함.'
 fig.text(.05,.073,msg,fontsize=13,fontweight='bold',color='#19384A')
 fig.text(.05,.052,note,fontsize=9.5,color='#596671')
 return fig

def quant_page():
 fig=frame('통과 시간과 주파수 변화량','46회 통과의 분포와 중앙값   /   점: 개별 통과, 굵은 선: 중앙값, 세로선: 사분위 범위',3)
 gs=fig.add_gridspec(1,2,left=.07,right=.96,bottom=.505,top=.83,wspace=.25)
 for j,col in enumerate(['duration_s','signed_peak_Hz']):
  ax=fig.add_subplot(gs[0,j]);clean(ax)
  for i,key in enumerate(C):
   for d,offset,color in [('left',-.13,'#007D88'),('right',.13,'#C86C32')]:
    g=df[(df.condition==key)&(df.direction==d)];v=g[col].to_numpy();x=i+offset
    jitter=np.linspace(-.042,.042,len(v));ax.scatter(x+jitter,v,s=22,color=color,alpha=.55,zorder=3)
    q1,med,q3=np.quantile(v,[.25,.5,.75]);ax.vlines(x,q1,q3,color=color,lw=3,zorder=4);ax.hlines(med,x-.08,x+.08,color=color,lw=3,zorder=5)
    ax.text(x,med+(.12 if j==0 else .06),f'{med:.3f}' if j==0 else f'{med:+.3f}',ha='center',fontsize=10,color=color,weight='bold')
  ax.set_xticks(range(3),[f'{SHORT[k]}\n좌 {S[k,"left"]["n_passages"]}회 · 우 {S[k,"right"]["n_passages"]}회' for k in C]);ax.set_xlim(-.5,2.5)
  ax.set_ylabel('신호 통과 시간 T (s)' if j==0 else '기준선 대비 피크 변화 Δf (Hz)')
  ax.set_title('8차에서 왼쪽 통과 시간이 더 깁니다' if j==0 else '8차의 상승과 10차의 하강',loc='left',weight='bold',pad=12)
  ax.set_ylim((0,3.6) if j==0 else (-.99,.90))
  if j==1:ax.axhline(0,color='#788A96',lw=.8,ls='--')
 fig.legend(handles=[Line2D([],[],marker='o',color='#007D88',ls='',label='왼쪽'),Line2D([],[],marker='o',color='#C86C32',ls='',label='오른쪽')],loc='center',bbox_to_anchor=(.5,.445),ncol=2,frameon=False)
 ax=fig.add_axes([.05,.185,.90,.215]);ax.axis('off')
 headers=['조건','방향','n (통과)','T 중앙값 [IQR] (s)','Δf 중앙값 [IQR] (Hz)','Δf/f0 (ppm)','피크-투-피크 (Hz)']
 rows=[]
 for k in C:
  for d in ['left','right']:
   s=S[k,d]
   def fmt(col,signed=False):
    f='+.3f' if signed else '.3f'
    return f'{s[col+"_median"]:{f}} [{s[col+"_q25"]:{f}}, {s[col+"_q75"]:{f}}]'
   rows.append([SHORT[k],D[d],str(s['n_passages']),fmt('duration_s'),fmt('signed_peak_Hz',True),f'{s["signed_peak_ppm_median"]:+.2f}',f'{s["peak_to_peak_Hz_median"]:.3f}'])
 tb=ax.table(cellText=rows,colLabels=headers,cellLoc='center',bbox=[0,0,1,1],colWidths=[.14,.06,.065,.245,.265,.105,.12]);tb.auto_set_font_size(False);tb.set_fontsize(9.4)
 for (i,j),cell in tb.get_celld().items():
  cell.set_edgecolor('white');cell.set_linewidth(1)
  cell.set_facecolor('#E4EBEF' if i==0 else ('#F1F5F7' if (i-1)//2%2==0 else '#FAFBFC'))
  cell.set_text_props(color='#243F51',weight='bold' if i==0 else 'normal')
 a=S['old8','left']['duration_s_median']/S['old8','right']['duration_s_median'];b=S['new8','left']['duration_s_median']/S['new8','right']['duration_s_median']
 fig.text(.05,.135,f'8차 좌/우 통과 시간 비: 기존 관 {a:.2f}배, 신규 관 {b:.2f}배.',fontsize=13,weight='bold',color='#19384A')
 fig.text(.05,.108,'신규 관의 |Δf|: 10차가 8차보다 왼쪽 1.89배·오른쪽 1.93배. 상대 변화 |Δf/f0|는 약 1.18배·1.21배.',fontsize=11,color='#344653')
 fig.text(.05,.079,'IQR = 25-75 백분위. 피크-투-피크는 보정 신호의 최댓값-최솟값이며, 기준선 대비 Δf와 다른 지표입니다.',fontsize=9.5,color='#596671')
 fig.text(.05,.056,'통과 시간은 주파수 신호의 응답 폭입니다. 관 전체의 이동 시간이나 영상으로 확인한 체류 시간이 아닙니다.',fontsize=9.5,color='#596671')
 return fig

def methods_page():
 fig=frame('분석 기준과 해석 범위','대표 신호의 선택과 정량화 방법   /   원본 CSV는 변경하지 않았습니다',4)
 def block(x,y,title,lines):
  fig.text(x,y,title,fontsize=16,weight='bold',color='#19384A')
  for k,line in enumerate(lines):fig.text(x,y-.033-k*.026,line,fontsize=10.7,color='#344653')
 block(.05,.853,'신호 처리와 지표 정의',[
  '1. Time_s, Frequency_Hz와 FlowDirection을 읽고 압력 명령별 구간을 분리했습니다.',
  '2. 12,500 Hz 원자료를 25점씩 평균하여 2 ms 간격으로 만들었습니다.',
  '3. Savitzky-Golay 5점·2차 다항식으로 약 10 ms 평활화했습니다.',
  '4. 사건 전후의 입자 없는 구간에 직선을 맞춰 기준선 드리프트를 뺐습니다.',
  '5. Δf는 8차의 양의 최댓값, 10차의 음의 최솟값입니다.',
  '6. T는 주 응답이 |Δf|의 10%를 처음·마지막으로 지나는 시각 차이입니다.',
  '   다중 봉우리 사이의 기준선 복귀는 하나의 통과 안에 포함했습니다.',
  '7. 대표 파형은 T와 Δf가 각 중앙값에 함께 가까운 통과를 선택했습니다.',
  '   두 편차를 각 IQR로 나눈 제곱합이 가장 작은 실제 통과입니다.'
 ])
 block(.56,.853,'데이터와 유동 조건',[
  '기존 관 8차: 201.769 s, 2,522,112점, 통과 13회',
  '신규 관 8차: 194.601 s, 2,432,512점, 통과 16회',
  '신규 관 10차: 177.521 s, 2,219,008점, 통과 17회',
  '주파수 결측과 비단조 시각 없음. 원자료 시간 간격은 80 µs입니다.',
  '8차 압력 명령: 오른쪽 A/B = 0.12/0.08 V, 왼쪽 0.08/0.12 V.',
  '10차 압력 명령: 오른쪽 A/B = 0.11/0.09 V, 왼쪽 0.08/0.12 V.',
  '실측 압력은 기존 관에서 없고 신규 관 8차에서는 후반에만 있습니다.',
  '모든 기록: 구동 비율 0.7, PLL 대역폭 UI 설정 80 Hz, AGC 켜짐.',
  '측정된 PLL 폐루프 대역폭은 기록에 없습니다.'
 ])
 block(.05,.540,'대표 통과의 원본 시간 위치',[])
 ax=fig.add_axes([.05,.325,.90,.18]);ax.axis('off')
 rows=[]
 for k in C:
  for d in ['left','right']:
   r=df[(df.condition==k)&(df.direction==d)&df.representative].iloc[0]
   rows.append([SHORT[k],D[d],f'{r.start_s:.3f}-{r.end_s:.3f}',f'{r.duration_s:.3f}',f'{r.signed_peak_Hz:+.3f}',f'{r.baseline_Hz/1000:.3f}'])
 tb=ax.table(cellText=rows,colLabels=['조건','방향','원본 시간 (s)','대표 T (s)','대표 Δf (Hz)','국소 f0 (kHz)'],cellLoc='center',bbox=[0,0,1,1]);tb.auto_set_font_size(False);tb.set_fontsize(10)
 for (i,j),cell in tb.get_celld().items():
  cell.set_edgecolor('white');cell.set_facecolor('#E4EBEF' if i==0 else '#F3F6F8')
  cell.set_text_props(color='#243F51',weight='bold' if i==0 else 'normal')
 block(.05,.288,'해석할 때 남는 조건',[
  '금속관 교체 후에도 8차 상승이 반복되어, 기존 금속관의 변형만으로 상승 응답을 설명하기는 어렵습니다.',
  '다만 관 교체 전후는 별도 측정이며 기준 주파수·설치 상태·PLL 이득이 다릅니다. 변형 유무를 직접 검증한 실험은 아닙니다.',
  '10차의 하강과 8차의 상승은 데이터에서 분명하지만, 원인이나 모드만의 인과 효과는 이 자료로 확정할 수 없습니다.',
  'n은 반복 통과 횟수입니다. 서로 다른 독립 입자 수를 확인할 수 없어 유의성 검정은 수행하지 않았습니다.',
  '입자는 사용자 설명을 따라 PS 400 µm로 표기했습니다. CSV 메타데이터의 SS 130-155 µm와 불일치합니다.',
  '시간은 호스트 재구성 시각이며, 영상 동기화로 입자 진입·이탈을 확인한 값은 아닙니다.'
 ])
 fig.text(.05,.072,'원본 식별: 16:18:09 3240c42f (기존 8차) · 17:14:44 1b000b1c (신규 8차) · 18:04:03 7bf6cd4c (신규 10차)',fontsize=9.2,color='#596671')
 fig.text(.05,.051,'상세 사건별 수치·기준선 적합 구간·임계값 민감도·원본 파일명은 동봉한 CSV와 분석 설명에 기록했습니다.',fontsize=9.2,color='#596671')
 return fig

if __name__ == '__main__':
 with PdfPages(OUT/'PS400um_comparison_posters.pdf',metadata={'Title':'PS 400 um: tube and mode comparisons','Author':'Research analysis','Subject':'46 particle passage signals, 6 representative waveforms'}) as pdf:
  for name,fig in [('01_tube_comparison',poster(['old8','new8'],False,1)),('02_mode_comparison',poster(['new8','new10'],True,2)),('03_quantitative_comparison',quant_page()),('04_analysis_methods',methods_page())]:
   pdf.savefig(fig)
   fig.savefig(OUT/f'{name}.png',dpi=240)
   if name.startswith(('01','02')):fig.savefig(OUT/f'{name}.svg')
   plt.close(fig)
 for name in ['event_metrics.csv','condition_summary.csv']:
  shutil.copy2(WORK/name,OUT/name)
 print(str(OUT),flush=True)
