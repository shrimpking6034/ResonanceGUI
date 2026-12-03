"""Exclusive FPGA Drive/PLL-noise experiments; no GUI or hardware on import."""
from dataclasses import dataclass, asdict, replace, field
from datetime import datetime, timezone
from pathlib import Path
import csv
import json
import random
import time

import numpy as np
from PyQt5.QtCore import QThread, Qt, pyqtSignal
from scipy.signal import detrend, welch
from fpga_auto_sweep import write_json
from fpga_initial_resonance import InitialResonanceWorker
from fpga_pll_refinement import ClosedLoopDelayWorker
from fpga_registers import pll_update_rate_hz
from pll_validation import PLLValidationSettings


@dataclass(frozen=True)
class PLLNoiseSettings:
    drives: tuple = (.05,.1,.2,.3,.5)
    warmup_s: float = 10.
    record_s: float = 60.
    repeats: int = 3
    randomize: bool = True
    seed: int = 0
    agc: bool = False
    blank: bool = False
    low_hz: float = 46000.
    high_hz: float = 50000.
    peak_half_width: float = 1/128
    delay_strategy: str = 'error_zero'
    validation_settings: dict = field(default_factory=dict)

    def validate(self, parameters):
        parameters.validate()
        PLLValidationSettings(**self.validation_settings).validate()
        if self.delay_strategy not in ('error_zero','optimized_peak'):
            raise ValueError('Invalid PLL noise delay strategy')
        if (not 1<=len(self.drives)<=30 or len(set(self.drives))!=len(self.drives) or
                any(not np.isfinite(d) or not 0<d<=1 for d in self.drives)):
            raise ValueError('Drive values must be unique and within (0, 1] FS.')
        if not isinstance(self.repeats,int) or not 1<=self.repeats<=20 or len(self.drives)*self.repeats>200:
            raise ValueError('Use 1-20 repeats and at most 200 runs.')
        if not np.isfinite(self.warmup_s) or not 0<=self.warmup_s<=600:
            raise ValueError('Warmup must be within 0-600 s.')
        if not np.isfinite(self.record_s) or not 1<=self.record_s<=600:
            raise ValueError('Recording must be within 1-600 s.')
        if not 0<self.low_hz<parameters.frequency_hz<self.high_hz<6250000:
            raise ValueError('Resonance bounds must contain the selected frequency.')
        if not 0<self.peak_half_width<=1/32:
            raise ValueError('Invalid peak search half width.')
        if parameters.mode.pll_datarate_decimation!=0:
            raise ValueError('PLL noise sweep requires UDP datarate decimation = 0.')
        if self.record_s*pll_update_rate_hz(parameters.cic_rate)>10_000_000:
            raise ValueError('Limit each recording to 10 million samples; increase CIC or shorten recording.')


def build_noise_runs(settings):
    rng=random.Random(settings.seed); rows=[]
    for repeat in range(1,settings.repeats+1):
        drives=list(settings.drives)
        if settings.randomize: rng.shuffle(drives)
        for drive in drives:
            index=len(rows)+1
            rows.append(dict(id=index,drive=float(drive),repeat=repeat,status='pending',
                             folder=f'run_{index:04d}',stage='pending',error=None,
                             delay_strategy=settings.delay_strategy))
    return rows


def noise_analysis(values, rate):
    """Unsmoothed Hz-domain metrics on a complete, contiguous recording."""
    y=np.asarray(values,dtype=float)
    if len(y)<16 or not np.all(np.isfinite(y)) or not np.isfinite(rate) or rate<=0:
        raise ValueError('Insufficient finite frequency samples.')
    t=np.arange(len(y))/rate
    residual=detrend(y-y.mean(),type='linear')
    slope=float(np.dot(t-t.mean(),y-y.mean())/np.dot(t-t.mean(),t-t.mean()))
    delta=np.diff(y); ds=float(1.4826*np.median(abs(delta-np.median(delta))))
    jump_limit=max(1e-6,8*ds)
    f,p=welch(residual,fs=rate,nperseg=min(len(y),max(16,int(round(2*rate)))))
    allan=[]
    for tau in (.001,.003,.01,.03,.1,.3,1.,3.,10.,30.):
        size=max(1,int(round(tau*rate))); count=len(y)//size
        if count<4: continue
        a=y[:count*size].reshape(count,size).mean(axis=1)
        b=residual[:count*size].reshape(count,size).mean(axis=1)
        allan.append(dict(tau_s=size/rate,allan_deviation_hz=float(np.sqrt(.5*np.mean(np.diff(a)**2))),
            detrended_allan_hz=float(np.sqrt(.5*np.mean(np.diff(b)**2))),clusters=count))
    summary=dict(samples=len(y),sample_rate_hz=rate,duration_s=len(y)/rate,
        mean_hz=float(y.mean()),raw_std_hz=float(y.std()),detrended_std_hz=float(residual.std()),
        frequency_span_hz=float(np.ptp(y)),
        quality_note='Constant frequency samples; zero measured variation is not proof of zero physical noise.' if np.ptp(y)==0 else None,
        drift_hz_per_s=slope,max_jump_hz=float(np.max(abs(delta))),
        jump_threshold_hz=jump_limit,jump_count=int(np.count_nonzero(abs(delta)>jump_limit)))
    if allan:
        closest=min(allan,key=lambda r:abs(r['tau_s']-.1))
        summary.update(allan_tau_s=closest['tau_s'],allan_hz=closest['allan_deviation_hz'])
    return summary,f,p,allan


def save_csv(path, rows, fields=None):
    rows=list(rows)
    if not rows and not fields: return
    with Path(path).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0]),extrasaction='ignore')
        w.writeheader();w.writerows(rows)


def group_noise_runs(runs):
    result=[]
    for drive in sorted(set(r['drive'] for r in runs)):
        group=[r for r in runs if r['drive']==drive and r['status']=='complete']
        strategies=sorted({r.get('delay_strategy','optimized_peak') for r in runs if r['drive']==drive})
        row=dict(drive=drive,delay_strategy=strategies[0] if len(strategies)==1 else 'mixed',
                 complete=len(group),failed=sum(r['drive']==drive and r['status']=='failed' for r in runs))
        for key in ('detrended_std_hz','drift_hz_per_s','allan_hz','q'):
            values=[r[key] for r in group if r.get(key) is not None]
            row[key+'_mean']=float(np.mean(values)) if values else None
            row[key+'_std']=float(np.std(values,ddof=1)) if len(values)>1 else None
        result.append(row)
    return result


class PLLNoiseSweepWorker(QThread):
    progress=pyqtSignal(str)
    diagnostic=pyqtSignal(object)
    run_done=pyqtSignal(object)
    def __init__(self,controller,parameters,settings,directory,*,context=None):
        super().__init__()
        settings.validate(parameters)
        self.controller,self.parameters,self.settings=controller,parameters,settings
        self.directory=Path(directory);self.context=context or {}
        self.runs=build_noise_runs(settings);self.stop_requested=False;self.active_child=None
        self.outcome=None

    def stop(self):
        self.stop_requested=True
        child=self.active_child
        if child is not None: child.stop()

    def _check(self):
        if self.stop_requested: raise InterruptedError('PLL noise experiment stopped')
        receiver=self.controller.receiver
        if receiver is not None and receiver.error is not None: raise ConnectionError(str(receiver.error))
        if getattr(self.controller,'dropped_local_batches',0): raise ConnectionError('Local UDP queue loss')

    def _stop_hardware(self):
        errors=[]
        for name in ('stop_output','stop_stream'):
            try: getattr(self.controller,name)()
            except Exception as exc: errors.append(f'{name}: {exc}')
        if errors: raise ConnectionError('; '.join(errors))

    def _transition_wait(self,seconds):
        end=time.monotonic()+seconds
        while time.monotonic()<end:
            self._check();self.msleep(10)

    def _restart_frequency_stream(self,p):
        # Keep feedback running while suppressing UDP output. This separates
        # magnitude/error payloads from the new frequency decoder.
        self._check();self.controller.stop_stream()
        off=replace(p.mode,signal_of_interest=0,send_data_to_pc=False)
        on=replace(p.mode,signal_of_interest=0,send_data_to_pc=True)
        self.controller.write_named('mode',off.encode());self._transition_wait(.2)
        self.controller.write_named('mode',on.encode());self._transition_wait(.2)
        self.controller.last_parameters=replace(p,mode=on)
        self.controller.start_stream(signal='frequency')
        return self.controller.last_parameters

    def _stage(self,worker):
        results=[];errors=[]
        worker.completed.connect(results.append,Qt.DirectConnection)
        worker.failed.connect(errors.append,Qt.DirectConnection)
        if hasattr(worker,'progress'): worker.progress.connect(self.progress.emit,Qt.DirectConnection)
        if hasattr(worker,'diagnostic'): worker.diagnostic.connect(self.diagnostic.emit,Qt.DirectConnection)
        self.active_child=worker
        try:
            self._check();worker.run();self._check()
            if errors:
                text='; '.join(errors)
                if any(s in text for s in ('UDP','receiver','복구 실패','정지 실패','저장 실패')):
                    raise ConnectionError(text)
                raise RuntimeError(text)
            if not results: raise RuntimeError('Validation returned no result')
            return results[-1]
        finally: self.active_child=None

    def _prepare(self,row,folder):
        # Lazy import avoids a GUI/backend import cycle; no nested event loop.
        from resonance_fpga_gui import FPGADelayCalibrationWorker
        p=replace(self.parameters,drive_amplitude_fraction=row['drive'],
                  mode=replace(self.parameters.mode,enable_agc=self.settings.agc,run=False,
                               send_data_to_pc=True,run_nco_at_fixed_frequency=False))
        row['stage']='resonance';self.progress.emit(f"Run {row['id']}: Drive {row['drive']:g} FS / resonance")
        initial=self._stage(InitialResonanceWorker(self.controller,p,low=self.settings.low_hz,
            high=self.settings.high_hz,reference=self.parameters.frequency_hz,directory=folder/'diagnostics'))
        center=initial['frequency_hz']
        half=min((p.maximum_frequency_hz-p.minimum_frequency_hz)/2,
                 center-self.settings.low_hz,self.settings.high_hz-center)
        if half<=0: raise RuntimeError('No capture range around selected resonance')
        p=replace(p,frequency_hz=center,resonator_q=initial['q'],
                  minimum_frequency_hz=center-half,maximum_frequency_hz=center+half)
        row.update(f0_hz=center,q=p.resonator_q)
        row['stage']='error_zero'
        calibration=self._stage(FPGADelayCalibrationWorker(self.controller,p,directory=folder/'diagnostics'))
        p=replace(p,pll_delay_turns=calibration['delay_turns'])
        self._check()
        self.controller.start_stream(signal='frequency');self.controller.apply_parameters(p)
        self.controller.start_tracking(stream=True);self.controller.restart_all_plls()
        peak=None;row['delay_strategy']=self.settings.delay_strategy
        row['amplitude_peak_confirmed']=False
        if self.settings.delay_strategy=='optimized_peak':
            row['stage']='amplitude_peak'
            peak=self._stage(ClosedLoopDelayWorker(self.controller,
                half_width=self.settings.peak_half_width,directory=folder/'diagnostics',
                validation_settings=PLLValidationSettings(**self.settings.validation_settings)))
            row['amplitude_peak_confirmed']=True
        p=self.controller.last_parameters
        if p is None or not p.mode.run or p.mode.run_nco_at_fixed_frequency:
            raise RuntimeError('PLL tracking not active after validation')
        if p.mode.enable_agc!=self.settings.agc or abs(p.drive_amplitude_fraction-row['drive'])>1e-9:
            raise RuntimeError('PLL conditions changed during validation')
        row['stage']='frequency_stream_transition'
        p=self._restart_frequency_stream(p)
        write_json(folder/'validation.json',dict(initial=initial,error_zero=calibration,peak=peak,
            delay_strategy=self.settings.delay_strategy,amplitude_peak_confirmed=row['amplitude_peak_confirmed'],
            applied_parameters=asdict(p),hardware_lock_flag_available=False))
        return p

    def _batches(self,p,*,check_capture=True):
        self._check()
        for batch in self.controller.drain_stream(200):
            if batch.channel!=self.controller.channel: continue
            if batch.missing_packets or batch.sequence_classification in ('gap','restart'):
                raise ConnectionError('UDP discontinuity during noise recording')
            x=np.asarray(batch.values,dtype=float)
            if not len(x): continue
            if not np.all(np.isfinite(x)): raise ConnectionError('Nonfinite frequency data')
            margin=.02*(p.maximum_frequency_hz-p.minimum_frequency_hz)
            if check_capture and np.any((x<=p.minimum_frequency_hz+margin)|(x>=p.maximum_frequency_hz-margin)):
                raise RuntimeError(f'PLL frequency reached capture boundary: observed=[{x.min():.3f}, {x.max():.3f}] Hz; '
                    f'allowed=({p.minimum_frequency_hz+margin:.3f}, {p.maximum_frequency_hz-margin:.3f}) Hz')
            yield batch,x

    def _warmup(self,row,p,folder):
        start=time.monotonic();deadline=start+max(6.,self.settings.warmup_s+5.)
        stable_start=None;medians=[];report=dict(accepted=False,batches=0,outside_batches=0,
            required_healthy_s=1.,configured_wait_s=self.settings.warmup_s)
        rate=pll_update_rate_hz(p.cic_rate)
        margin=.02*(p.maximum_frequency_hz-p.minimum_frequency_hz)
        low=p.minimum_frequency_hz+margin;high=p.maximum_frequency_hz-margin
        report.update(capture_low_hz=low,capture_high_hz=high)
        fields=['elapsed_s','host_monotonic_s','min_hz','max_hz','median_hz','in_capture','healthy_s']
        try:
            with (folder/'warmup.csv').open('w',newline='',encoding='utf-8-sig') as f:
                writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
                while True:
                    self._check();now=time.monotonic()
                    for batch,x in self._batches(p,check_capture=False):
                        median=float(np.median(x));inside=bool(np.all((x>low)&(x<high)))
                        report.update(batches=report['batches']+1,last_min_hz=float(x.min()),last_max_hz=float(x.max()))
                        if inside:
                            if stable_start is None: stable_start=batch.host_monotonic_s
                            medians.append((batch.host_monotonic_s,median,len(x)))
                            medians=[v for v in medians if v[0]>=batch.host_monotonic_s-1.1]
                            healthy=max(0.,batch.host_monotonic_s-stable_start)
                        else:
                            report['outside_batches']+=1
                            if 'first_outside' not in report:
                                report['first_outside']=dict(min_hz=float(x.min()),max_hz=float(x.max()),
                                    samples=x[:16].tolist(),elapsed_s=now-start)
                            stable_start=None;medians=[];healthy=0.
                        writer.writerow(dict(elapsed_s=now-start,host_monotonic_s=batch.host_monotonic_s,
                            min_hz=float(x.min()),max_hz=float(x.max()),median_hz=median,in_capture=inside,healthy_s=healthy))
                        if (inside and healthy>=1. and now-start>=self.settings.warmup_s and
                                len(medians)>=3 and sum(v[2] for v in medians)>=.5*rate):
                            values=np.array([v[1] for v in medians]);center=float(np.median(values))
                            jitter=float(1.4826*np.median(abs(values-center)))
                            allowed=min(.25*p.frequency_hz/p.resonator_q,
                                        .45*(p.maximum_frequency_hz-p.minimum_frequency_hz))
                            report.update(center_hz=center,jitter_hz=jitter,offset_limit_hz=allowed,
                                          jitter_limit_hz=allowed/4)
                            if abs(center-p.frequency_hz)<=allowed and jitter<=allowed/4:
                                report.update(accepted=True,elapsed_s=now-start,healthy_s=healthy)
                                row['tracking_ready']=True
                                return
                    if now>=deadline:
                        raise RuntimeError(f'PLL warmup could not establish stable frequency tracking: '
                            f'last=[{report.get("last_min_hz")}, {report.get("last_max_hz")}] Hz; '
                            f'capture=({low:.3f}, {high:.3f}) Hz; outside batches={report["outside_batches"]}')
                    self.msleep(10)
        finally:
            report['elapsed_s']=time.monotonic()-start
            write_json(folder/'warmup.json',report)

    def _record(self,row,p,folder):
        rate=pll_update_rate_hz(p.cic_rate)
        row['stage']='warmup'
        self.progress.emit(f"Run {row['id']}: warmup {self.settings.warmup_s:g} s / AGC={self.settings.agc}")
        self._warmup(row,p,folder)
        wanted=int(round(rate*self.settings.record_s));parts=[];count=0
        row['stage']='recording';start=time.monotonic();last_progress=0.
        first_host=last_host=None;first_size=0
        with (folder/'raw_frequency.csv').open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.writer(f)
            writer.writerow(['Time_s','Frequency_Hz','Host_monotonic_s','PacketIndex','SequenceClassification'])
            while count<wanted:
                self._check()
                if time.monotonic()-start>max(2*self.settings.record_s+3,self.settings.record_s+10):
                    raise TimeoutError('Frequency recording timed out')
                for batch,x in self._batches(p):
                    x=x[:wanted-count]
                    if not len(x): continue
                    if first_host is None: first_host=batch.host_monotonic_s;first_size=len(x)
                    last_host=batch.host_monotonic_s
                    writer.writerows(((count+i)/rate,float(v),batch.host_monotonic_s,
                        batch.packet_index,batch.sequence_classification) for i,v in enumerate(x))
                    parts.append(x.copy());count+=len(x);row['samples']=count
                now=time.monotonic()
                if now-last_progress>.5:
                    self.progress.emit(f"Run {row['id']}: {count}/{wanted} samples")
                    last_progress=now
                self.msleep(5)
        duration=last_host-first_host+first_size/rate
        row['host_delivery_rate_hz']=count/duration if duration>0 else None
        if row['host_delivery_rate_hz'] is None or abs(row['host_delivery_rate_hz']/rate-1)>.1:
            raise RuntimeError('Host delivery rate differs from expected CIC rate by >10%')
        values=np.concatenate(parts)
        summary,f,psd,allan=noise_analysis(values,rate)
        row.update(summary)
        save_csv(folder/'psd.csv',(dict(frequency_hz=float(a),psd_hz2_per_hz=float(b)) for a,b in zip(f,psd)))
        save_csv(folder/'allan.csv',allan)
        write_json(folder/'analysis.json',dict(summary=summary,allan=allan,
            detrending='one least-squares line across the recording; no smoothing',
            allan_method='non-overlapping contiguous blocks, raw and detrended frequency in Hz',
            time_axis='reconstructed from CIC; hardware timestamps and lock bit unavailable',
            blank=self.settings.blank,agc=self.settings.agc))

    def _save(self,status,error=None):
        write_json(self.directory/'experiment.json',dict(version=2,type='pll_drive_noise',status=status,error=error,
            settings=asdict(self.settings),parameters=asdict(self.parameters),context=self.context,runs=self.runs))
        fields=['id','drive','repeat','status','stage','f0_hz','q','detrended_std_hz','raw_std_hz',
                'drift_hz_per_s','allan_tau_s','allan_hz','samples','host_delivery_rate_hz','jump_count',
                'delay_strategy','amplitude_peak_confirmed','tracking_ready','error','quality_note','folder']
        save_csv(self.directory/'summary.csv',self.runs,fields)
        save_csv(self.directory/'drive_statistics.csv',group_noise_runs(self.runs))

    def run(self):
        status='complete';error=None;created=False
        try:
            self.directory.mkdir(parents=True,exist_ok=False);created=True
            self._save('running')
            for row in self.runs:
                self._check();self._stop_hardware()
                folder=self.directory/row['folder'];folder.mkdir()
                row.update(status='running',started_at_utc=datetime.now(timezone.utc).isoformat())
                write_json(folder/'settings.json',dict(condition=dict(row),settings=asdict(self.settings),
                    baseline_parameters=asdict(self.parameters),
                    requested_parameters=asdict(replace(self.parameters,drive_amplitude_fraction=row['drive'],
                        mode=replace(self.parameters.mode,enable_agc=self.settings.agc,run=False,
                                     send_data_to_pc=True,run_nco_at_fixed_frequency=False)))))
                self._save('running')
                try:
                    p=self._prepare(row,folder);self._record(row,p,folder)
                    self._check();row.update(status='complete',stage='complete')
                except InterruptedError:
                    row.update(status='stopped',error='Stopped');raise
                except (ConnectionError,OSError) as exc:
                    row.update(status='failed',error=str(exc));raise
                except Exception as exc:
                    row.update(status='failed',error=str(exc))
                finally:
                    try: self._stop_hardware()
                    except Exception as exc:
                        row.update(status='failed',error=str(exc));raise
                    finally:
                        row['finished_at_utc']=datetime.now(timezone.utc).isoformat()
                        write_json(folder/'result.json',row)
                        self._save('running');self.run_done.emit(dict(row))
            if any(r['status']=='failed' for r in self.runs): status='complete_with_failures'
        except InterruptedError: status='stopped'
        except Exception as exc:
            status='failed';error=str(exc)
            running=next((r for r in self.runs if r['status'] in ('running','failed') and not r.get('error')),None)
            if running: running.update(status='failed',error=error)
        finally:
            if created:
                try: self._stop_hardware()
                except Exception as exc: status='failed';error=f'{error or ""} {exc}'
                try:
                    self._save(status,error)
                    export_noise_comparison(self.directory)
                except Exception as exc:
                    status='failed';error=f'{error or ""} Save/export: {exc}'
                    try: self._save(status,error)
                    except Exception: pass
            self.outcome=dict(status=status,error=error,runs=self.runs,directory=str(self.directory))


def load_noise_experiment(directory):
    directory=Path(directory)
    experiment=json.loads((directory/'experiment.json').read_text(encoding='utf-8'))
    if experiment.get('type')!='pll_drive_noise' or experiment.get('version') not in (1,2):
        raise ValueError('Not a PLL Drive Noise experiment')
    strategy=experiment['settings'].setdefault('delay_strategy','optimized_peak')
    for row in experiment['runs']:
        row.setdefault('delay_strategy',strategy)
        if row['status']=='complete': row.setdefault('amplitude_peak_confirmed',strategy=='optimized_peak')
    curves=[]
    for row in experiment['runs']:
        if row['status']!='complete': continue
        name=row['folder'];folder=(directory/name).resolve()
        if Path(name).name!=name or '/' in name or '\\' in name or not folder.is_relative_to(directory.resolve()):
            raise ValueError('Invalid run folder')
        psd=np.genfromtxt(folder/'psd.csv',delimiter=',',names=True,encoding='utf-8-sig')
        adev=np.genfromtxt(folder/'allan.csv',delimiter=',',names=True,encoding='utf-8-sig')
        curves.append((row,np.atleast_1d(psd),np.atleast_1d(adev)))
    return experiment,curves


def export_noise_comparison(directory):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    experiment,curves=load_noise_experiment(directory)
    fig=Figure(figsize=(13,4.5),layout='constrained');FigureCanvasAgg(fig)
    axes=fig.subplots(1,3)
    drives=sorted(set(row['drive'] for row,_,_ in curves));seen=set()
    for row,psd,adev in curves:
        label=f"{row['drive']:g} FS" if row['drive'] not in seen else None
        seen.add(row['drive']);color=f'C{drives.index(row["drive"])%10}'
        axes[0].plot(row['drive'],row['detrended_std_hz'],'o')
        mask=(psd['frequency_hz']>0)&(psd['psd_hz2_per_hz']>0)
        axes[1].loglog(psd['frequency_hz'][mask],psd['psd_hz2_per_hz'][mask],label=label,color=color,alpha=.7)
        mask=adev['allan_deviation_hz']>0
        axes[2].loglog(adev['tau_s'][mask],adev['allan_deviation_hz'][mask],label=label,color=color,alpha=.7)
    stats=[r for r in group_noise_runs(experiment['runs']) if r['complete']]
    if stats:
        axes[0].errorbar([r['drive'] for r in stats],[r['detrended_std_hz_mean'] for r in stats],
            yerr=[r['detrended_std_hz_std'] or 0. for r in stats],color='black',capsize=3)
    axes[0].set(xlabel='Drive (FS)',ylabel='Detrended std (Hz)')
    axes[1].set(xlabel='Fourier frequency (Hz)',ylabel='PSD (Hz²/Hz)')
    axes[2].set(xlabel='Tau (s)',ylabel='Raw Allan deviation (Hz)')
    if curves: axes[2].legend(fontsize=6)
    for ax in axes: ax.grid(alpha=.2)
    fig.suptitle(f"PLL noise / delay={experiment['settings']['delay_strategy']} / AGC={experiment['settings']['agc']} / blank={experiment['settings']['blank']}")
    fig.savefig(Path(directory)/'comparison.png',dpi=150);fig.clear()
