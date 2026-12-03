import csv,json
from pathlib import Path
W=Path(__file__).resolve().parent
ROOT=W.parents[1]
O=ROOT/'outputs/ps400um_20261106_tables'
O.mkdir(parents=True,exist_ok=True)
stats=json.loads((W/'summary.json').read_text(encoding='utf-8'))
with (W/'event_metrics.csv').open(encoding='utf-8-sig') as f:
    events=list(csv.DictReader(f))
for r in events:
    for k,v in list(r.items()):
        if k in ['condition','direction','flow_direction','source_file']:continue
        r[k]=v=='True' if k=='representative' else float(v)
names={'old8':'기존 관 8차','new8':'신규 관 8차','new10':'신규 관 10차'}
dirs={'left':'왼쪽','right':'오른쪽'}
s={(r['condition'],r['direction']):r for r in stats}
texts=['PS 400 µm 비교표 (측정일: 2026-11-06)','',
       'T와 Δf는 통과별 지표의 중앙값입니다. n은 독립 입자 수가 아니라 통과 횟수입니다.',
       'T는 기준선 보정 응답의 피크 10% 첫·마지막 경계 간 시간이며 관 전체 이동 시간이 아닙니다.',
       'Δf는 국소 기준선 대비 주 피크 변화입니다. 양수는 상승, 음수는 하강입니다.','']
def table(title,headers,rows):
    texts.extend([title,'\t'.join(headers)])
    texts.extend('\t'.join(map(str,r)) for r in rows)
    texts.append('')
for title,keys in [('1. 8차 모드의 기존·신규 금속관 비교',['old8','new8']),('2. 신규 금속관의 8차·10차 모드 비교',['new8','new10'])]:
    rows=[]
    for k in keys:
        l=s[k,'left'];r=s[k,'right']
        rows.append([names[k],l['n_passages'],r['n_passages'],f'{l["duration_s_median"]:.3f}',f'{r["duration_s_median"]:.3f}',f'{l["signed_peak_Hz_median"]:+.3f}',f'{r["signed_peak_Hz_median"]:+.3f}'])
    table(title,['조건','왼쪽 n','오른쪽 n','왼쪽 T (s)','오른쪽 T (s)','왼쪽 Δf (Hz)','오른쪽 Δf (Hz)'],rows)
rows=[]
for k in ['old8','new8']:
    l=s[k,'left']['duration_s_median'];r=s[k,'right']['duration_s_median']
    rows.append([names[k],f'{l:.3f}',f'{r:.3f}',f'{l/r:.2f}',f'{l-r:.3f}'])
table('3. 8차 모드의 왼쪽·오른쪽 통과 시간 비교',['조건','왼쪽 T (s)','오른쪽 T (s)','좌/우 비율 (배)','좌-우 (s)'],rows)
rows=[]
for num,den in [('new8','old8'),('new10','new8')]:
    for d in dirs:
        a=s[num,d];b=s[den,d]
        rows.append([names[num]+'/'+names[den],dirs[d],f'{a["duration_s_median"]/b["duration_s_median"]:.3f}',f'{abs(a["signed_peak_Hz_median"]/b["signed_peak_Hz_median"]):.3f}',f'{abs(a["signed_peak_ppm_median"]/b["signed_peak_ppm_median"]):.3f}',f'{(a["duration_s_median"]/b["duration_s_median"]-1)*100:+.1f}%'])
table('4. 관 교체 및 모드 변경 시 중앙값 비율',['비교 (분자/분모)','방향','T 비율','|Δf| 비율','|ppm| 비율','T 변화율'],rows)
rows=[]
for k in names:
    for d in dirs:
        r=s[k,d]
        rows.append([names[k],dirs[d],r['n_passages'],f'{r["duration_s_median"]:.3f}',f'{r["duration_s_q25"]:.3f}',f'{r["duration_s_q75"]:.3f}',f'{r["signed_peak_Hz_median"]:+.3f}',f'{r["signed_peak_Hz_q25"]:+.3f}',f'{r["signed_peak_Hz_q75"]:+.3f}',f'{r["signed_peak_ppm_median"]:+.2f}',f'{r["peak_to_peak_Hz_median"]:.3f}'])
table('5. 전체 정량 통계',['조건','방향','n','T 중앙값 (s)','T 25% (s)','T 75% (s)','Δf 중앙값 (Hz)','Δf 25% (Hz)','Δf 75% (Hz)','Δf/f0 중앙값 (ppm)','피크-투-피크 중앙값 (Hz)'],rows)
rows=[]
for k in names:
    for d in dirs:
        r=next(r for r in events if r['condition']==k and r['direction']==d and r['representative'])
        rows.append([names[k],dirs[d],f'{r["start_s"]:.3f}',f'{r["end_s"]:.3f}',f'{r["duration_s"]:.3f}',f'{r["signed_peak_Hz"]:+.3f}',f'{r["baseline_Hz"]/1000:.3f}'])
table('6. 포스터에 사용한 대표 파형의 수치 (중앙값 표와 구분)',['조건','방향','원본 시작 (s)','원본 종료 (s)','대표 T (s)','대표 Δf (Hz)','국소 f0 (kHz)'],rows)
texts+=['해석 기준',
        '- IQR은 25-75 백분위 범위입니다. 피크-투-피크는 보정 신호 최댓값-최솟값입니다.',
        '- 10차의 오른쪽 압력 명령 차이는 0.02 V, 8차는 0.04 V이므로 모드만의 효과로 단정할 수 없습니다.',
        '- 사용자 설명의 PS 400 µm를 따랐습니다. 원본 메타데이터의 SS 130-155 µm와 불일치합니다.',
        '- 대표 6개 파형은 T와 Δf가 조건별 중앙값에 함께 가까운 실제 통과를 선택했습니다.']
(O/'PS400um_comparison_tables.txt').write_text('\n'.join(texts)+'\n',encoding='utf-8-sig')
(W/'tables_input.json').write_text(json.dumps({'stats':stats,'events':events},ensure_ascii=False),encoding='utf-8')
print(str(O))
