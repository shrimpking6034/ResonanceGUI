"""Standalone historical-comparison graphs using the established English style."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
HISTORY=ROOT/'outputs/01a1bb85-db6f-7dc2-9d93-1174d9a89853/historical_sweeps.json'
sys.path.insert(0,str(ROOT/'analysis_outputs/triton_x100_B_english'))
import export_individual_figures as previous
from resonance_fit import model_response

PNG,SVG,PREVIEW=OUT/'png',OUT/'svg',OUT/'previews'
SPECS={
    'C':dict(label='05 Nov auto',color='#0072B2',marker='o'),
    'B':dict(label='06 Nov run B',color='#D55E00',marker='s'),
    'M1':dict(label='06 Nov manual 14:49',color='#7A828E',marker='x'),
    'M2':dict(label='06 Nov manual 14:50',color='#6F4A99',marker='D'),
    'O1':dict(label='02 Oct open ATM',color='#009E73',marker='^'),
    'O2':dict(label='02 Oct closed ATM',color='#56B4E9',marker='v'),
    'O3':dict(label='02 Oct closed vacuum',color='#CC79A7',marker='P'),
}
GROUPS=[
    dict(stem='mode_08_same_band',prefix='Mode 8',mode=8,ids=['C','B'],
         purpose='Same recorded mode and overlapping measured bands.'),
    dict(stem='mode_08_all_historical',prefix='Recorded Mode 8',mode=8,ids=['O1','O2','O3','C','B'],
         purpose='Same recorded mode label; October and November bands are different.',different_bands=True),
    dict(stem='mode_05_november',prefix='Mode 5 | November Setup',mode=5,ids=['C','M1','M2'],
         purpose='November automatic sweep and the two manual follow-up measurements.'),
    dict(stem='mode_05_october',prefix='Mode 5 | October Setup',mode=5,ids=['O1','O2','O3'],
         purpose='October chamber-condition comparison within the earlier setup.'),
    dict(stem='mode_07_historical',prefix='Recorded Mode 7',mode=7,ids=['O1','O2','O3','C'],
         purpose='Earlier mode-7 traces, with accepted, rejected and unresolved results distinguished.'),
]
DATA={}
VALIDATION=[]
EXPORTED=[]


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def read_npz(path):
    with np.load(path) as data:
        return {k:data[k].copy() for k in data.files}


def load_data():
    history=read_json(HISTORY)
    # Reuse the same inputs as the completed comparison workbook.
    for item in history['input_hashes']:
        path=ROOT/item['path']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==item['sha256'],path
    sources={d['id']:ROOT/d['relative_path'] for d in history['datasets']}
    sources['B']=ROOT/'기본연구202611/auto_sweep_20261106_180847_685493'
    selected={(source,group['mode']) for group in GROUPS for source in group['ids']}
    for source in SPECS:
        directory=sources[source]
        session=read_json(directory/'session.json')
        with (directory/'summary.csv').open(encoding='utf-8-sig',newline='') as stream:
            summary={int(r['mode']):r for r in csv.DictReader(stream)}
        for record in session['records']:
            mode=record['mode']
            if (source,mode) not in selected:
                continue
            stages={s['stage']:read_npz(directory/(s['file']+'.npz')) for s in record['stages']}
            for raw in stages.values():
                assert np.all(np.diff(raw['freqs'])>0)
                assert np.all(np.isfinite(raw['R']))
                assert np.allclose(raw['R'],np.hypot(raw['X'],raw['Y']),rtol=1e-12)
            accepted=record.get('fit_accepted') is True and record['status']=='complete'
            entry=dict(record=record,stages=stages,accepted=accepted,directory=directory,
                       fit_stage=None,grid=None,z=None)
            if 'fit' in record:
                saved=read_npz(directory/f'mode_{mode:02d}_fit.npz')
                fit=record['fit']
                matches=[name for name,raw in stages.items() if raw['freqs'].shape==saved['freqs'].shape
                         and np.allclose(raw['freqs'],saved['freqs'],rtol=0,atol=1e-6)]
                assert len(matches)==1,(source,mode,matches)
                name=matches[0]
                raw=stages[name]
                z=model_response(raw['freqs'],fit['parameters'],float(raw['freqs'].mean()),fit.get('resonance_sign',1))
                assert np.allclose(abs(z),saved['R'],rtol=1e-9)
                assert np.allclose(np.exp(1j*np.angle(z)),np.exp(1j*np.deg2rad(saved['theta'])),atol=1e-8)
                assert np.isclose(record['q'],float(summary[mode]['q']),rtol=1e-12)
                assert np.isclose(fit['linewidth_hz'],record['f0_hz']/record['q'],rtol=1e-12)
                entry['fit_stage']=name
                entry['grid']=np.linspace(raw['freqs'].min(),raw['freqs'].max(),2200)
                entry['z']=model_response(entry['grid'],fit['parameters'],float(raw['freqs'].mean()),fit.get('resonance_sign',1))
                VALIDATION.append(dict(dataset=source,mode=mode,fit_grid_stage=name,accepted=accepted,
                                       saved_curve_matches=True,q_matches_summary=True))
            # The selected retry belongs to the final saved fit. Missing fits still have measured traces.
            entry['selected_stage']=entry['fit_stage'] or next(
                name for name in ('fine_retry','fine','coarse_retry','coarse') if name in stages)
            # An unresolved coarse retry covers only a narrow candidate; show the complete search instead.
            if record['status']=='ambiguous' and 'coarse' in stages:
                entry['selected_stage']='coarse'
            entry['raw']=stages[entry['selected_stage']]
            DATA[(source,mode)]=entry
    assert len(DATA)==15
    assert sum(d['accepted'] for d in DATA.values())==11
    return history


def source_label(source,entry,q=False):
    label=SPECS[source]['label']
    if entry['accepted']:
        return label
    status=entry['record']['status']
    reason={'ambiguous':'peak unresolved','fine_not_found':'no peak','not_found':'no peak',
            'fit_review':'fit not accepted'}.get(status,'no accepted fit')
    return f'{label} ({reason}{"; Q unavailable" if q else ""})'


def canvas(group,kind,legend_rows=2,q=False):
    fig=plt.figure(figsize=(14,9),facecolor='white')
    subject={'sweep':'Frequency Sweep','amplitude':'Resonance Amplitude',
             'phase':'Resonance Phase','q':'Quality Factor'}[kind]
    if group.get('different_bands'):
        subject={'sweep':'Frequency Sweep (Different Bands)','amplitude':'Amplitude (Different Bands)',
                 'phase':'Phase (Different Bands)','q':'Q (Different Bands)'}[kind]
    fig.suptitle(f"{group['prefix']} | {subject}",x=.105,y=.955,ha='left',fontsize=28,fontweight='bold')
    top=.79-max(0,legend_rows-2)*.04
    ax=fig.add_axes([.105,.13,.845,top-.13])
    ax.grid(axis='y',zorder=0)
    ax.tick_params(labelsize=16,length=5,direction='out')
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.set_xlabel('Fitted resonance frequency (kHz)' if q else 'Frequency (kHz)',fontsize=20,labelpad=12)
    ax.set_ylabel('Quality factor, Q' if q else 'Unwrapped phase (deg)' if kind=='phase'
                  else r'Amplitude ($10^6$ counts)',fontsize=20,labelpad=12)
    return fig,ax,top


def place_legend(fig,handles,labels,top,columns=2):
    fig.legend(handles,labels,loc='center',bbox_to_anchor=(.53,(top+.925)/2),
               ncol=columns,fontsize=12.5,columnspacing=1.8,handlelength=3)


def save(fig,stem,group,kind):
    previous.save(fig,stem)
    EXPORTED.append(dict(filename=stem,mode=group['mode'],group=group['stem'],kind=kind,
                         datasets=group['ids']))


def trace_plot(group,kind):
    sources=group['ids']
    entries=[DATA[(s,group['mode'])] for s in sources]
    have_fit=any(e['accepted'] for e in entries)
    have_aux=kind=='sweep' and any(len(e['stages'])>1 for e in entries)
    count=len(sources)+int(have_fit)+int(have_aux)
    fig,ax,top=canvas(group,kind,legend_rows=(count+1)//2)
    handles,labels=[],[]
    lows,highs=[],[]
    for source,entry in zip(sources,entries):
        spec=SPECS[source]
        color,marker=spec['color'],spec['marker']
        raw=entry['raw']
        f=raw['freqs']/1000
        if kind=='sweep':
            for name,stage in entry['stages'].items():
                if name!=entry['selected_stage']:
                    ax.plot(stage['freqs']/1000,stage['R']/1e6,color=color,lw=1.1,alpha=.30)
                lows.append(stage['freqs'].min()/1000)
                highs.append(stage['freqs'].max()/1000)
        else:
            lows.append(float(f.min()))
            highs.append(float(f.max()))
        if kind=='phase':
            observed=np.rad2deg(np.unwrap(np.deg2rad(raw['theta'])))
        else:
            observed=raw['R']/1e6
        ax.plot(f,observed,color=color,lw=1.5,marker=marker,ms=4.5,mfc='white',
                mew=1.0,markevery=max(1,len(f)//115))
        if entry['accepted']:
            if kind=='phase':
                model=np.rad2deg(np.unwrap(np.angle(entry['z'])))
                model+=360*round((np.median(observed)-np.median(model))/360)
            else:
                model=abs(entry['z'])/1e6
            ax.plot(entry['grid']/1000,model,color=color,lw=2.5,ls='--')
        handles.append(Line2D([],[],color=color,lw=1.5,marker=marker,ms=5,mfc='white'))
        labels.append(source_label(source,entry))
    if have_fit:
        handles.append(Line2D([],[],color=previous.NAVY,lw=2.5,ls='--'))
        labels.append('Accepted complex fit')
    if have_aux:
        handles.append(Line2D([],[],color=previous.GRAY,lw=1.2,alpha=.4))
        labels.append('Coarse / earlier sweep')
    ax.set_xlim(min(lows),max(highs))
    if kind=='sweep':
        low,high=ax.get_ylim()
        ax.set_ylim(0,max(high,1e-6))
    place_legend(fig,handles,labels,top)
    save(fig,f"{group['stem']}_{kind}",group,kind)


def q_plot(group):
    fig,ax,top=canvas(group,'q',legend_rows=(len(group['ids'])+1)//2,q=True)
    handles,labels=[],[]
    xs,ys=[],[]
    for source in group['ids']:
        entry=DATA[(source,group['mode'])]
        spec=SPECS[source]
        if entry['accepted']:
            record=entry['record']
            handle=ax.errorbar(record['f0_hz']/1000,record['q'],
                xerr=record['fit']['f0_std_hz']/1000,yerr=record['fit']['q_std'],
                fmt=spec['marker'],color=spec['color'],ms=9,capsize=4,elinewidth=1.6,
                mfc=spec['color'],linestyle='none',zorder=3)
            xs.append(record['f0_hz']/1000)
            ys.append(record['q'])
        else:
            # An empty legend handle signals unavailability without drawing a zero or rejected Q.
            handle=Line2D([],[],color=spec['color'],marker='x',ms=8,ls='none')
        handles.append(handle)
        labels.append(source_label(source,entry,q=True))
    assert xs
    pad=max(.15,.12*(max(xs)-min(xs)))
    ax.set_xlim(min(xs)-pad,max(xs)+pad)
    ax.set_ylim(0,max(ys)*1.25)
    place_legend(fig,handles,labels,top)
    save(fig,f"{group['stem']}_q",group,'q')


def write_support(history):
    rows=[]
    for (source,mode),entry in DATA.items():
        r=entry['record']
        rows.append(dict(dataset=source,label=SPECS[source]['label'],mode=mode,status=r['status'],
            fit_accepted=entry['accepted'],f0_hz=r.get('f0_hz',''),saved_q=r.get('q',''),
            accepted_q=r.get('q','') if entry['accepted'] else '',
            q_fit_standard_error=r.get('fit',{}).get('q_std',''),
            selected_raw_stage=entry['selected_stage'],fit_grid_stage=entry['fit_stage'] or '',
            source_folder=entry['directory'].name))
    with (OUT/'comparison_results.csv').open('w',encoding='utf-8-sig',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    notes='''Historical sweep comparison graphs

All graphs use the established 14 x 9 inch style with English titles,
axis labels and legends only. PNG: 300 dpi, 4200 x 2700 pixels.
SVG: vector curves and outlined fonts. Each graph is a separate file.

There are five comparison groups, with four graphs in each group:
frequency sweep, resonance amplitude, unwrapped phase and quality factor.

Groups:
1. mode_08_same_band: 05 Nov auto vs current 06 Nov run B.
   Both the recorded mode number and measured frequency band match.
2. mode_08_all_historical: October sources, 05 Nov auto and run B.
   Only the mode label is common to the October/November groups;
   their measured frequency bands do not overlap.
3. mode_05_november: 05 Nov auto and the 06 Nov manual measurements.
4. mode_05_october: October open-ATM, closed-ATM and closed-vacuum sources.
5. mode_07_historical: all four historical mode-7 records.

Raw curves are shown for rejected and unresolved results. Their statuses
are stated in the legend. Accepted complex fits alone are overlaid.
No rejected Q is plotted, and a missing Q is never plotted as zero.
The 06 Nov manual 14:49 mode-5 measurement has no accepted peak.
The 05 Nov mode-7 peak is unresolved; the October ATM mode-7 fits are
not accepted. Thus only the October vacuum source has an accepted
mode-7 Q among these sources.

Quality-factor charts plot Q against fitted resonance frequency.
Horizontal/vertical error bars are the stored internal fit standard
errors of f0/Q. They do not include repeatability or model uncertainty.
No lines connect independent measurements in these charts.

Fine retries are matched to the exact grid in the saved fit file.
The accepted manual mode-5 result uses fine_retry, as do the two
rejected October ATM mode-7 traces. No new fits were performed.
Phase is unwrapped within each measured trace; its own fitted curve
is aligned by whole 360-degree turns. Phase branches are not aligned
between datasets. The acquisition phase/delay settings differ.
The raw amplitude in counts is not voltage/displacement calibrated;
drive fractions also differ between some of these measurements.

Modes 5 and 7 were not measured in current run B (which covers 8-13).
Their graphs compare earlier measurements only. No historical match
was found for current B modes 9-13, so no additional comparison curves
are generated for those modes. Run A is omitted from the graphs.

The mode-5 November fits have no detected two-sided amplitude -3 dB
crossings and are complex-fit estimates. The October and November
theory settings and measurement conditions differ; a shared mode label
does not establish a controlled comparison or a concentration effect.

Full numeric results, conditions and provenance are in the previously
delivered historical_sweep_comparison.xlsx. The accompanying CSV retains
saved rejected Q values solely as diagnostic data in saved_q, separately
from accepted_q. Those rejected values do not enter quality-factor charts.
'''
    (OUT/'README.txt').write_text(notes,encoding='utf-8')
    (OUT/'verification.json').write_text(json.dumps(dict(chart_count=len(EXPORTED),
        source_traces=len(DATA),accepted_traces=sum(e['accepted'] for e in DATA.values()),
        checked_fits=VALIDATION,charts=EXPORTED,
        chart_text_policy='English titles, axis labels, legends and numeric axis ticks only',
        historical_input_hashes_verified=True),indent=2),encoding='utf-8')


def package():
    path=OUT/'historical_comparison_graphs_English.zip'
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for directory in (PNG,SVG):
            for file in sorted(directory.iterdir()):
                z.write(file,directory.name+'/'+file.name)
        for name in ['README.txt','comparison_results.csv','verification.json','export_history_graphs.py']:
            z.write(OUT/name,name)
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        assert len(z.namelist())==44


def main():
    for directory in (OUT,PNG,SVG,PREVIEW):
        directory.mkdir(parents=True,exist_ok=True)
    history=load_data()
    previous.PNG,previous.SVG,previous.PREVIEW=PNG,SVG,PREVIEW
    previous.style()
    for group in GROUPS:
        for kind in ('sweep','amplitude','phase'):
            trace_plot(group,kind)
        q_plot(group)
        print(f"Exported {group['stem']}: sweep, amplitude, phase, Q",flush=True)
    assert len(EXPORTED)==20
    write_support(history)
    package()
    print('Completed 20 PNG + 20 SVG comparison graphs; saved fits and English-only text policy verified.',flush=True)


if __name__=='__main__':
    main()
