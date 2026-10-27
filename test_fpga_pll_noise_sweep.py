import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json
import tempfile
import time
import unittest

import numpy as np
from PyQt5.QtCore import QThread,pyqtSignal
from PyQt5.QtWidgets import QApplication
from fpga_pll_noise_sweep import (PLLNoiseSettings,PLLNoiseSweepWorker,build_noise_runs,
    noise_analysis,save_csv,load_noise_experiment,group_noise_runs)
from fpga_registers import PLLUserParameters,ModeFields
from test_resonance_fpga_gui import FakeFPGA


def parameters():
    return PLLUserParameters(39000,38500,39500,50,80,cic_rate=8000,
        mode=ModeFields(enable_agc=True,run_nco_at_fixed_frequency=False))


def settings(**kwargs):
    return PLLNoiseSettings(drives=(.1,.2),warmup_s=0,record_s=1,repeats=1,
                           randomize=False,low_hz=37000,high_hz=41000,**kwargs)


class PreparedWorker(PLLNoiseSweepWorker):
    fail_drive=None
    fatal_drive=None
    stop_drive=None
    def _prepare(self,row,folder):
        if row['drive']==self.fail_drive: raise RuntimeError('No credible peak')
        if row['drive']==self.fatal_drive: raise ConnectionError('UDP receiver failed')
        if row['drive']==self.stop_drive:
            self.stop();self._check()
        row.update(f0_hz=39000.,q=50.)
        return replace(self.parameters,drive_amplitude_fraction=row['drive'])
    def _record(self,row,p,folder):
        y=np.random.default_rng(row['id']).normal(39000,.1,2000)
        summary,f,psd,adev=noise_analysis(y,2000.)
        row.update(summary)
        save_csv(folder/'psd.csv',(dict(frequency_hz=float(a),psd_hz2_per_hz=float(b)) for a,b in zip(f,psd)))
        save_csv(folder/'allan.csv',adev)


class NoiseSweepTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.app=QApplication.instance() or QApplication([])

    def test_plan_repeats_randomization_and_validation(self):
        p=parameters();s=replace(settings(),repeats=3,randomize=True,seed=19)
        s.validate(p);a=build_noise_runs(s);b=build_noise_runs(s)
        self.assertEqual(a,b)
        self.assertEqual(len(a),6)
        for repeat in (1,2,3): self.assertEqual(sorted(r['drive'] for r in a if r['repeat']==repeat),[.1,.2])
        for bad in [replace(s,drives=(0.,)),replace(s,drives=(.1,.1)),replace(s,record_s=float('nan'))]:
            with self.assertRaises(ValueError): bad.validate(p)
        with self.assertRaises(ValueError): s.validate(replace(p,mode=replace(p.mode,pll_datarate_decimation=1)))

    def test_noise_metrics_separate_drift_and_preserve_psd_tone(self):
        fs=1000.;t=np.arange(10000)/fs
        y=39000+2*t+.2*np.sin(2*np.pi*50*t)
        summary,f,p,adev=noise_analysis(y,fs)
        self.assertAlmostEqual(summary['drift_hz_per_s'],2.,places=3)
        self.assertAlmostEqual(summary['detrended_std_hz'],.2/np.sqrt(2),places=3)
        self.assertAlmostEqual(f[np.argmax(p)],50.)
        self.assertGreater(summary['raw_std_hz'],summary['detrended_std_hz']*20)
        self.assertTrue(any(r['tau_s']==.1 for r in adev))

    def test_condition_failure_is_saved_and_next_drive_runs(self):
        with tempfile.TemporaryDirectory() as parent:
            c=FakeFPGA();w=PreparedWorker(c,parameters(),settings(),Path(parent)/'experiment')
            w.fail_drive=.1;w.run()
            self.assertEqual(w.outcome['status'],'complete_with_failures')
            experiment,curves=load_noise_experiment(w.directory)
            self.assertEqual([r['status'] for r in experiment['runs']],['failed','complete'])
            self.assertEqual(len(curves),1)
            self.assertTrue((w.directory/'comparison.png').exists())
            self.assertEqual(group_noise_runs(w.runs)[0]['complete'],0)
            self.assertFalse(c.running)

    def test_transport_failure_aborts_remaining_drives(self):
        with tempfile.TemporaryDirectory() as parent:
            w=PreparedWorker(FakeFPGA(),parameters(),settings(),Path(parent)/'experiment')
            w.fatal_drive=.1;w.run()
            self.assertEqual(w.outcome['status'],'failed')
            self.assertEqual(w.runs[1]['status'],'pending')
            result=json.loads((w.directory/'run_0001/result.json').read_text(encoding='utf-8'))
            self.assertIn('UDP',result['error'])

    def test_stop_saves_current_state_and_never_starts_next_condition(self):
        with tempfile.TemporaryDirectory() as parent:
            w=PreparedWorker(FakeFPGA(),parameters(),settings(),Path(parent)/'experiment')
            w.stop_drive=.1;w.run()
            self.assertEqual(w.outcome['status'],'stopped')
            self.assertEqual([r['status'] for r in w.runs],['stopped','pending'])

    def test_failed_hardware_stop_is_fatal(self):
        class StopFails(FakeFPGA):
            def stop_output(self): raise OSError('stop failed')
        with tempfile.TemporaryDirectory() as parent:
            w=PreparedWorker(StopFails(),parameters(),settings(),Path(parent)/'experiment');w.run()
            self.assertEqual(w.outcome['status'],'failed')
            self.assertTrue(all(r['status']=='pending' for r in w.runs))

    def test_existing_directory_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as parent:
            path=Path(parent);(path/'keep.txt').write_text('keep')
            w=PreparedWorker(FakeFPGA(),parameters(),settings(),path);w.run()
            self.assertEqual(w.outcome['status'],'failed')
            self.assertEqual((path/'keep.txt').read_text(),'keep')
            self.assertFalse((path/'experiment.json').exists())

    def test_collector_retains_raw_samples_and_exact_sample_count(self):
        # Actual collector with timestamped synthetic batches, no child stages.
        class Stream(FakeFPGA):
            index=0
            def drain_stream(self,*args):
                self.index+=1
                fs=12500.;n=1000
                t=np.arange(n)/fs+(self.index-1)*n/fs
                return [SimpleNamespace(channel=0,missing_packets=0,sequence_classification='normal',
                    values=39000+.01*np.sin(2*np.pi*20*t),host_monotonic_s=self.index*n/fs,packet_index=self.index)]
        with tempfile.TemporaryDirectory() as folder:
            c=Stream();w=PLLNoiseSweepWorker(c,parameters(),settings(),Path(folder)/'unused')
            row={'id':1};w._record(row,parameters(),Path(folder))
            self.assertEqual(row['samples'],12500)
            self.assertLess(abs(row['host_delivery_rate_hz']/12500.-1),.1)
            raw=np.genfromtxt(Path(folder)/'raw_frequency.csv',delimiter=',',names=True,encoding='utf-8-sig')
            self.assertEqual(len(raw),12500)
            self.assertAlmostEqual(raw['Time_s'][-1],12499/12500.)
            self.assertTrue((Path(folder)/'analysis.json').exists())

    def test_collector_preserves_partial_csv_on_discontinuity(self):
        class Stream(FakeFPGA):
            index=0
            def drain_stream(self,*args):
                self.index+=1
                return [SimpleNamespace(channel=0,missing_packets=1 if self.index>18 else 0,
                    sequence_classification='normal',values=np.ones(1000)*39000.,
                    host_monotonic_s=self.index*.08,packet_index=self.index)]
        with tempfile.TemporaryDirectory() as folder:
            w=PLLNoiseSweepWorker(Stream(),parameters(),settings(),Path(folder)/'unused')
            with self.assertRaises(ConnectionError): w._record({'id':1},parameters(),Path(folder))
            self.assertTrue((Path(folder)/'raw_frequency.csv').exists())
            self.assertGreater((Path(folder)/'raw_frequency.csv').stat().st_size,100)

    def test_real_prepare_pipeline_passes_drive_agc_and_stages(self):
        c=FakeFPGA();stages=[]
        class Child(QThread):
            completed=pyqtSignal(object);failed=pyqtSignal(str);progress=pyqtSignal(str)
            def __init__(self,kind,params=None): super().__init__();self.kind=kind;self.params=params
            def stop(self): pass
            def run(self):
                stages.append(self.kind)
                if self.params:
                    self.asserted=(self.params.drive_amplitude_fraction,self.params.mode.enable_agc)
                    self.completed.emit(dict(frequency_hz=39000.,q=55.) if self.kind=='resonance' else dict(delay_turns=.3))
                else:
                    self.completed.emit(dict(delay_turns=.3))
        with tempfile.TemporaryDirectory() as folder, \
             patch('fpga_pll_noise_sweep.InitialResonanceWorker',lambda controller,p,**kw:Child('resonance',p)), \
             patch('resonance_fpga_gui.FPGADelayCalibrationWorker',lambda controller,p,**kw:Child('calibration',p)), \
             patch('fpga_pll_noise_sweep.ClosedLoopDelayWorker',lambda *args,**kw:Child('peak')):
            w=PLLNoiseSweepWorker(c,parameters(),replace(settings(),delay_strategy='optimized_peak'),Path(folder)/'unused')
            row=dict(id=1,drive=.2);applied=w._prepare(row,Path(folder))
            self.assertEqual(stages,['resonance','calibration','peak'])
            self.assertEqual(applied.drive_amplitude_fraction,.2)
            self.assertFalse(applied.mode.enable_agc)
            self.assertEqual(applied.resonator_q,55.)
            self.assertAlmostEqual(applied.pll_delay_turns,.3)
            c.stop_output()

    def test_default_zero_strategy_does_not_require_amplitude_optimization(self):
        c=FakeFPGA()
        class Child(QThread):
            completed=pyqtSignal(object);failed=pyqtSignal(str);progress=pyqtSignal(str)
            def __init__(self,result): super().__init__();self.result=result
            def stop(self): pass
            def run(self): self.completed.emit(self.result)
        with tempfile.TemporaryDirectory() as folder, \
             patch('fpga_pll_noise_sweep.InitialResonanceWorker',lambda *a,**kw:Child(dict(frequency_hz=39000.,q=55.))), \
             patch('resonance_fpga_gui.FPGADelayCalibrationWorker',lambda *a,**kw:Child(dict(delay_turns=.3))), \
             patch('fpga_pll_noise_sweep.ClosedLoopDelayWorker',side_effect=AssertionError('must not run')):
            w=PLLNoiseSweepWorker(c,parameters(),settings(),Path(folder)/'unused')
            row=dict(id=1,drive=.1);p=w._prepare(row,Path(folder))
            self.assertAlmostEqual(p.pll_delay_turns,.3)
            self.assertFalse(row['amplitude_peak_confirmed'])
            self.assertEqual(row['delay_strategy'],'error_zero')
            validation=json.loads((Path(folder)/'validation.json').read_text(encoding='utf-8'))
            self.assertIsNone(validation['peak'])
            self.assertTrue(p.mode.run)
            self.assertTrue(p.mode.send_data_to_pc)
            c.stop_output()

    def test_warmup_rejects_transition_packets_then_requires_healthy_interval(self):
        class Stream(FakeFPGA):
            index=0
            def drain_stream(self,*args):
                self.index+=1
                value=1296. if self.index<=3 else 39000.
                return [SimpleNamespace(channel=0,missing_packets=0,sequence_classification='normal',
                    values=np.ones(1000)*value,host_monotonic_s=self.index*.08,packet_index=self.index)]
        with tempfile.TemporaryDirectory() as folder:
            w=PLLNoiseSweepWorker(Stream(),parameters(),settings(),Path(folder)/'unused')
            row={'id':1};w._warmup(row,parameters(),Path(folder))
            report=json.loads((Path(folder)/'warmup.json').read_text(encoding='utf-8'))
            self.assertTrue(report['accepted'])
            self.assertEqual(report['outside_batches'],3)
            self.assertEqual(report['first_outside']['min_hz'],1296.)
            self.assertGreaterEqual(report['healthy_s'],1.)
            self.assertTrue(row['tracking_ready'])

    def test_persistent_capture_failure_is_not_hidden_by_warmup(self):
        class Stream(FakeFPGA):
            def drain_stream(self,*args):
                return [SimpleNamespace(channel=0,missing_packets=0,sequence_classification='normal',
                    values=np.ones(1000)*1296.,host_monotonic_s=0.,packet_index=1)]
        ticks=iter(np.arange(0,30,.5))
        with tempfile.TemporaryDirectory() as folder, \
             patch('fpga_pll_noise_sweep.time',SimpleNamespace(monotonic=lambda:next(ticks))):
            w=PLLNoiseSweepWorker(Stream(),parameters(),settings(),Path(folder)/'unused')
            with self.assertRaisesRegex(RuntimeError,'1296.0'):
                w._warmup({'id':1},parameters(),Path(folder))
            report=json.loads((Path(folder)/'warmup.json').read_text(encoding='utf-8'))
            self.assertFalse(report['accepted'])
            self.assertGreater(report['outside_batches'],0)

    def test_legacy_experiment_keeps_original_peak_strategy(self):
        from dataclasses import asdict
        original=asdict(settings());original.pop('delay_strategy')
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'experiment.json'
            saved=dict(version=1,type='pll_drive_noise',settings=original,runs=[],status='complete')
            path.write_text(json.dumps(saved),encoding='utf-8')
            experiment,_=load_noise_experiment(folder)
            self.assertEqual(experiment['settings']['delay_strategy'],'optimized_peak')
            self.assertNotIn('delay_strategy',json.loads(path.read_text(encoding='utf-8'))['settings'])

    def test_gui_background_start_finish_and_offline_open(self):
        import resonance_gui as gui
        from resonance_fpga_gui import FPGAMainWindow
        c=FakeFPGA()
        with tempfile.TemporaryDirectory() as parent, patch.object(gui,'STATE_DIR',Path(parent)/'state'), \
             patch.object(FPGAMainWindow,'_connect_hardware',lambda w:setattr(w,'fpga',c)), \
             patch('fpga_pll_noise_gui.PLLNoiseSweepWorker',PreparedWorker):
            window=FPGAMainWindow()
            try:
                window.pll_center_spin.setValue(39000);window.f_start_spin.setValue(37000);window.f_stop_spin.setValue(41000)
                window.noise_drives.setText('.1, .2');window.noise_repeats.setValue(1)
                window.noise_duration.setValue(1);window.noise_warmup.setValue(0)
                directory=Path(parent)/'experiment'
                window.start_pll_noise_sweep(directory=directory)
                self.assertIsNotNone(window.noise_worker)
                self.assertFalse(window.noise_start.isEnabled());self.assertTrue(window.noise_stop.isEnabled())
                limit=time.monotonic()+10
                while window.noise_worker is not None and time.monotonic()<limit:
                    self.app.processEvents();time.sleep(.01)
                self.assertIsNone(window.noise_worker)
                self.assertFalse(c.running)
                self.assertEqual(window.noise_table.rowCount(),2)
                window.open_pll_noise_sweep(directory=directory)
                self.assertEqual(window.tabs.currentIndex(),window.noise_tab_index)
                self.assertTrue(window.noise_start.isEnabled())
            finally:
                if window.noise_worker is not None:
                    window.noise_worker.stop();window.noise_worker.wait(5000);self.app.processEvents()
                window.close()
