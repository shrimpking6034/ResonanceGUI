"""Publication exports; pressure mapping follows the user's correction."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from resonance_fit import model_response

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'analysis_outputs/vacuum_atm_1019_1020'
V = ROOT/'챔버/1020/auto_sweep_20261020_ATM_2'
A = ROOT/'챔버/1019/auto_sweep_20261019_after_code_revision_vacuum'
COLORS = {'Vacuum':'#0072B2', 'Atmospheric':'#D55E00'}
with (OUT/'comparison.csv').open(encoding='utf-8-sig') as f:
    rows=list(csv.DictReader(f))
accepted=[r for r in rows if r['both_fits_accepted']=='True']
records={label:{int(r['mode']):r for r in json.loads((p/'session.json').read_text(encoding='utf-8-sig'))['records']}
         for label,p in [('Vacuum',V),('Atmospheric',A)]}

def style(poster=False):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':17 if poster else 10,
        'axes.labelsize':19 if poster else 11,'axes.titlesize':21 if poster else 11,
        'axes.linewidth':1.1 if poster else .8,'xtick.direction':'in','ytick.direction':'in',
        'xtick.major.size':5,'ytick.major.size':5,'legend.frameon':False,
        'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})

def clean(ax):
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(which='both',top=False,right=False)

def save(fig,name):
    for ext in ('png','pdf','svg'):
        fig.savefig(OUT/f'{name}.{ext}',dpi=400 if 'paper' in name else 300,bbox_inches='tight')
    plt.close(fig)

def comparison(poster=False):
    style(poster)
    fig,axs=plt.subplots(1,3,figsize=(17.5,5.8) if poster else (10.2,3.5))
    fig.subplots_adjust(left=.065,right=.985,bottom=.27 if poster else .25,top=.81 if poster else .88,wspace=.36)
    m=np.array([int(r['mode']) for r in rows])
    for label,key,offset,marker in [('Vacuum','vacuum_q',-.13,'o'),('Atmospheric','atm_q',.13,'s')]:
        for r in rows:
            good=r['both_fits_accepted']=='True'
            axs[0].plot(int(r['mode'])+offset,float(r[key]),marker=marker,ms=9 if poster else 5,
                color=COLORS[label],mfc=COLORS[label] if good else 'white',alpha=1 if good else .45,ls='none')
    for r in rows:
        good=r['both_fits_accepted']=='True'
        x=int(r['mode']); color='#333333' if good else '#b9bdc4'
        axs[1].plot(x,float(r['q_ratio_vacuum_over_atm']),'o',color=color,
            mfc=color if good else 'white',ms=8 if poster else 5)
        axs[2].plot(x,float(r['delta_f_vacuum_minus_atm_hz']),'o',color=color,
            mfc=color if good else 'white',ms=8 if poster else 5)
    axs[1].axhline(1,color='.55',lw=.8,ls='--'); axs[2].axhline(0,color='.55',lw=.8,ls='--')
    for i,(ax,ylabel) in enumerate(zip(axs,['Quality factor, $Q$','$Q_\\mathrm{vac}/Q_\\mathrm{atm}$','$f_\\mathrm{vac}-f_\\mathrm{atm}$ (Hz)'])):
        clean(ax); ax.set_xlabel('Mode number'); ax.set_ylabel(ylabel)
        ax.set_xticks(m); ax.set_xlim(.5,9.5)
        ax.text(-.16,1.07,'abc'[i],transform=ax.transAxes,fontweight='bold',fontsize=23 if poster else 13)
    axs[0].set_ylim(0,390)
    handles=[Line2D([],[],color=COLORS[l],marker=mk,ls='none',label=l) for l,mk in [('Vacuum','o'),('Atmospheric','s')]]
    axs[0].legend(handles=handles,fontsize=15 if poster else 8.5,loc='upper right')
    fig.text(.065,.045,'Open symbols: at least one fit requires review (modes 1, 7, 8).  |  Drive fraction: 0.3',fontsize=13 if poster else 8,color='.35')
    if poster:
        fig.suptitle('Vacuum vs atmospheric resonance',x=.065,ha='left',y=1.01,fontsize=30,fontweight='bold')
    save(fig,'comparison_poster' if poster else 'comparison_paper')

def read_fit(label,p,mode=3):
    r=records[label][mode]
    # Use the exact final frequency grid saved alongside the accepted fit,
    # including retry selection, rather than assuming the first fine sweep.
    fit_saved=np.load(p/f'mode_{mode:02d}_fit.npz')
    candidates=[p/f'mode_{mode:02d}_fine_retry.npz',p/f'mode_{mode:02d}_fine.npz']
    raw=None
    for candidate in candidates:
        if candidate.exists():
            d=np.load(candidate)
            if 'freqs' in d and d['freqs'].shape==fit_saved['freqs'].shape and np.allclose(d['freqs'],fit_saved['freqs'],rtol=0,atol=1e-6):
                raw={k:d[k].copy() for k in d.files}; break
    if raw is None: raise ValueError(f'No raw sweep matches final fit: {label}')
    f=raw['freqs']; fit=r['fit']; grid=np.linspace(f.min(),f.max(),1800)
    z=model_response(grid,fit['parameters'],float(np.mean(f)),fit.get('resonance_sign',1))
    z_check=model_response(f,fit['parameters'],float(np.mean(f)),fit.get('resonance_sign',1))
    assert np.allclose(abs(z_check),fit_saved['R'],rtol=1e-9)
    return r,raw,grid,z

def fitting(poster=False):
    style(poster)
    fig,axs=plt.subplots(2,2,figsize=(15,9) if poster else (7.5,5.5),sharex='col')
    fig.subplots_adjust(left=.1,right=.98,bottom=.17,top=.84 if poster else .9,wspace=.25,hspace=.13)
    for col,(label,p) in enumerate([('Atmospheric',A),('Vacuum',V)]):
        r,raw,grid,z=read_fit(label,p)
        f=raw['freqs']; color=COLORS[label]
        scale=1e6
        axs[0,col].plot(f/1000,raw['R']/scale,'o',ms=5 if poster else 2.5,mfc='white',mec=color,mew=.9,label='Measured')
        axs[0,col].plot(grid/1000,abs(z)/scale,color=color,lw=2 if poster else 1.4,label='Complex fit')
        # Unwrap both with the same branch convention and a 360-degree offset.
        phase_fit=np.rad2deg(np.unwrap(np.angle(z)))
        phase_raw=np.rad2deg(np.unwrap(np.deg2rad(raw['theta'])))
        phase_raw+=360*round((phase_fit[0]-phase_raw[0])/360)
        axs[1,col].plot(f/1000,phase_raw,'o',ms=5 if poster else 2.5,mfc='white',mec=color,mew=.9)
        axs[1,col].plot(grid/1000,phase_fit,color=color,lw=2 if poster else 1.4)
        axs[0,col].set_title(f'{label} | Mode 3',color=color,pad=12,fontweight='bold')
        axs[0,col].text(.97,.80,f"$f_0$ = {r['f0_hz']:.2f} Hz\n$Q$ = {r['q']:.2f}\n$R^2_\\mathrm{{complex}}$ = {r['fit_quality']['complex_r_squared']:.4f}",
            transform=axs[0,col].transAxes,va='top',ha='right',fontsize=14 if poster else 8)
        axs[0,col].legend(loc='upper right',fontsize=13 if poster else 7.5)
        axs[1,col].set_xlabel('Frequency (kHz)')
        for ax in axs[:,col]: clean(ax); ax.set_xlim(6.74,6.99)
        for row in range(2):
            axs[row,col].text(-.15,1.05,'abcd'[row*2+col],transform=axs[row,col].transAxes,fontweight='bold',fontsize=23 if poster else 12)
    axs[0,0].set_ylabel('Amplitude ($10^6$ counts)'); axs[1,0].set_ylabel('Phase (deg)')
    # Equal vertical scales allow a direct visual comparison.
    for row in range(2):
        lo=min(ax.get_ylim()[0] for ax in axs[row]); hi=max(ax.get_ylim()[1] for ax in axs[row])
        for ax in axs[row]: ax.set_ylim(lo,hi)
    fig.text(.1,.045,'Symbols: measured data. Lines: stored complex-resonance fit (resonance + linear complex background).\nBoth fits accepted; amplitude in instrument counts. No refitting or background subtraction.',fontsize=12 if poster else 7.5,color='.35')
    if poster: fig.suptitle('Representative resonance fits',x=.1,ha='left',y=.99,fontweight='bold',fontsize=30)
    save(fig,'mode03_fit_poster' if poster else 'mode03_fit_paper')

for poster in (False,True):
    comparison(poster); fitting(poster)

notes='''# Figure notes and corrected pressure mapping

User-corrected labels (original source files remain unchanged):
- Atmospheric: 챔버/1019/auto_sweep_20261019_after_code_revision_vacuum
- Vacuum: 챔버/1020/auto_sweep_20261020_ATM_2

comparison_paper / comparison_poster: Q, Q vacuum/atmospheric ratio, and vacuum-minus-atmospheric frequency shift. Open symbols mark modes with at least one unaccepted fit; no pressure conclusion should rely on these points. Error bars are omitted: repeatability and pressure uncertainty were not measured here.

mode03_fit_paper / mode03_fit_poster: representative third-mode raw amplitude and phase with the stored fitted complex response. Chosen because both fits are accepted and complex R-squared exceeds 0.998 for both conditions, not because it maximizes the condition difference. Both panels use common axes. Raw frequency grids were verified against the stored fit arrays, and regenerated model values were verified against saved fitted amplitudes. Lines are evaluated densely from saved parameters, not a new fit. Counts are not displacement calibration. Complex R-squared is not amplitude-only R-squared. High reduced chi-square in the saved fits means statistical/model agreement should not be described as noise-limited.

All figures exported as PNG, PDF, SVG. English figure labels are used for publication. Actual chamber pressures are absent from the saved metadata; user labels identify conditions only. The same saved mode number does not independently establish identical physical mode shapes. Only the two primary runs are relabeled; other run conditions remain unverified.
'''
(OUT/'figure_notes.md').write_text(notes,encoding='utf-8')
print('Created four figure sets in',OUT)
