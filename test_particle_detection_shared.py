"""Scientific parity and import regression tests, without instrument access."""
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import gc
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd

from particle_detection import (DetectionOptions, analyze_snapshot, detect_offline,
                                AnalysisCancelled)
from particle_review_core import Settings, detect,pressure_changes,_pressure_changes_block
from particle_review_io import load_review_csv


def signal():
    t = np.arange(0, 105, .001)
    f = 40700 + .1*t + np.random.default_rng(17).normal(0, .025, len(t))
    for first, spacing, count in ((10, .07, 7), (25.9, .07, 7), (47, .3, 7),
                                   (65, .09, 6), (80, .09, 8), (99, .09, 7)):
        for peak in range(count):
            f -= .7*np.exp(-.5*((t-first-spacing*peak)/(.18*spacing))**2)
    return pd.DataFrame(dict(Time_s=t,Frequency_Hz=f,
        PressureCommand_A_V=np.where(t<30,.121,.091),PressureCommand_B_V=.079))


class SharedDetectionTests(unittest.TestCase):
    def test_pressure_chunk_boundary_keeps_feedback_and_switch_transitions(self):
        count=500010;t=np.arange(count)*.001
        data=pd.DataFrame(dict(Time_s=t,PressureCommand_A_V=np.where(t<250,.1,.2),
                               PressureCommand_B_V=.08,PressureControlMode='manual_voltage',SwitchEvent=0))
        data.loc[250000:,'PressureControlMode']='differential_feedback'
        data.loc[500000,'SwitchEvent']=1
        pd.testing.assert_frame_equal(pressure_changes(data),_pressure_changes_block(data))

    def test_high_rate_matches_live_stride_without_roundoff_at_4khz(self):
        for dt,expected in ((.00025,1),(.000125,2)):
            t=np.arange(0,10,dt);data=pd.DataFrame(dict(Time_s=t,Frequency_Hz=40000+0*t))
            _,_,report=detect_offline(data,Settings(reference_start=.6,reference_end=7.4))
            self.assertEqual(report['sample_stride'],expected)

    def test_fast_and_replay_confirm_same_complete_trains_across_blocks(self):
        data=signal();settings=Settings(reference_start=.6,reference_end=7.4)
        for sg in (False,True):
            with self.subTest(sg=sg):
                fast,thresholds,report=detect_offline(data,settings,DetectionOptions(
                    block_s=18,savgol_enabled=sg))
                replay,_,_=detect_offline(data,settings,DetectionOptions(
                    processing='replay',savgol_enabled=sg),thresholds=thresholds)
                self.assertEqual(len(fast),4)
                self.assertEqual(len(replay),len(fast))
                for a,b in zip(fast,replay):
                    for key in ('time_s','event_start_s','event_end_s','confirmed_at_s'):
                        self.assertAlmostEqual(a[key],b[key],places=8)
                    self.assertAlmostEqual(a['depth_hz'],b['depth_hz'],places=7)
                self.assertEqual(report['sample_stride'],1)
                self.assertTrue(all(e['depth_metric']=='peak_prominence' for e in fast))
                self.assertAlmostEqual(fast[-1]['pressure_delay_s'],fast[-1]['time_s']-30)

    def test_gap_does_not_join_a_partial_transit(self):
        data=signal();data=data.loc[~data.Time_s.between(10.18,10.19)]
        events,_,_=detect_offline(data,Settings(reference_start=.6,reference_end=7.4),
                                  DetectionOptions(block_s=18))
        self.assertEqual(len(events),3)
        self.assertFalse(any(e['time_s']<20 for e in events))

    def test_short_local_optimization_preserves_full_record_pressure_context(self):
        t=np.arange(0,30,.001);f=40000+.01*t-.7*np.exp(-.5*((t-20)/.025)**2)
        data=pd.DataFrame(dict(Time_s=t,Frequency_Hz=f,PressureCommand_A_V=(t>=2)*.1,
                               PressureCommand_B_V=0.))
        events,_=detect(data,Settings())
        self.assertEqual(len(events),1)
        self.assertAlmostEqual(events[0]['pressure_delay_s'],18,places=3)
        self.assertGreater(events[0]['depth_hz'],.69)

    def test_cancel_preserves_callers_data(self):
        data=signal();original=data.Frequency_Hz.copy()
        with self.assertRaises(AnalysisCancelled):
            detect_offline(data,Settings(),cancelled=lambda:True)
        np.testing.assert_array_equal(data.Frequency_Hz,original)

    def test_live_worker_uses_identical_instrument_free_snapshot(self):
        from PyQt5 import QtWidgets
        from resonance_gui import LiveParticleAnalysisWorker
        app=QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        data=signal().iloc[:18000];settings=Settings(reference_start=.6,reference_end=7.4)
        thresholds=analyze_snapshot(data.Time_s[:8000],data.Frequency_Hz[:8000],settings,profile='mode7')['thresholds']
        worker=LiveParticleAnalysisWorker(data.Time_s,data.Frequency_Hz,settings,thresholds,profile='mode7',after_s=8)
        got=[];worker.completed.connect(got.append);worker.run()
        expected=analyze_snapshot(data.Time_s,data.Frequency_Hz,settings,thresholds,profile='mode7',after_s=8)
        self.assertEqual(got, [expected])


class ImportTests(unittest.TestCase):
    def test_large_detector_history_survives_regular_and_cached_import(self):
        limit = csv.field_size_limit()
        history = json.dumps([i / 4 for i in range(30000)])
        self.assertGreater(len(history), 131072)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'raw.csv'
            with path.open('w', encoding='utf-8-sig', newline='') as handle:
                writer = csv.writer(handle)
                writer.writerow(['# Metadata', 'Particle_detector_analysis_ends_s', history])
                writer.writerow(['Time_s', 'Frequency_Hz'])
                writer.writerows((i / 1000, 40750.) for i in range(30))
            for use_cache in (False, True, True):
                data, metadata = load_review_csv(path, use_cache=use_cache)
                self.assertEqual(metadata['Particle_detector_analysis_ends_s'], history)
                self.assertEqual(len(data), 30)
                self.assertEqual(csv.field_size_limit(), limit)
                del data
            gc.collect()

    def test_lossless_cache_preserves_text_pressure_modes_and_invalidates_on_change(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'raw.csv';root=Path(folder)/'cache'
            data=signal().iloc[:30000].copy()
            data['PressureControlMode']='manual_voltage';data.loc[100:200,'PressureControlMode']='differential_feedback'
            data['SessionID']='example';data['PressureControlLog']=np.nan
            data.to_csv(path,index=False,float_format='%.17g')
            first,meta=load_review_csv(path,use_cache=True,cache_root=root)
            np.testing.assert_array_equal(first.Frequency_Hz,data.Frequency_Hz)
            self.assertEqual(first.PressureControlMode.iloc[150],'differential_feedback')
            self.assertFalse(first.attrs['import']['cache_hit'])
            with patch('particle_review_io.pd.read_csv',side_effect=AssertionError('CSV re-parsed')):
                second,_=load_review_csv(path,use_cache=True,cache_root=root)
            self.assertTrue(second.attrs['import']['cache_hit'])
            np.testing.assert_array_equal(second.Time_s,first.Time_s)
            del first,second;gc.collect()
            data.loc[1000,'Frequency_Hz']+=1.;data.to_csv(path,index=False,float_format='%.17g')
            third,_=load_review_csv(path,use_cache=True,cache_root=root)
            self.assertFalse(third.attrs['import']['cache_hit'])
            self.assertAlmostEqual(third.Frequency_Hz.iloc[1000],data.Frequency_Hz.iloc[1000])
            del third;gc.collect()

    def test_cancelled_cache_never_becomes_reusable(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'raw.csv';root=Path(folder)/'cache';signal().to_csv(path,index=False)
            with self.assertRaises(AnalysisCancelled):
                load_review_csv(path,use_cache=True,cache_root=root,cancelled=lambda:True)
            self.assertFalse(list(root.glob('*.json')))


class ReviewIntegrationTests(unittest.TestCase):
    def test_overview_retains_narrow_extrema_and_nan_gaps(self):
        from particle_review_gui import overview_trace
        t=np.arange(100000)*.001;f=np.zeros(len(t));f[1234]=-99;f[80001]=10;f[4100]=np.nan
        x,y=overview_trace(t,f,budget=1000)
        self.assertLess(len(x),1010)
        self.assertIn(t[1234],x);self.assertIn(t[80001],x)
        self.assertEqual(np.nanmin(y),-99);self.assertEqual(np.nanmax(y),10)
        self.assertTrue(np.isnan(y).any())

    def test_mode7_worker_review_save_restore_and_metric_separation(self):
        from PyQt5 import QtWidgets
        from particle_review_gui import ReviewWindow,Worker
        app=QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        with tempfile.TemporaryDirectory() as folder:
            source=Path(folder)/'raw.csv';signal().to_csv(source,index=False)
            window=ReviewWindow(Path(folder)/'sensitivity.json')
            window.error=lambda message:self.fail(message)
            window.load_file(source)
            window.detection_sg.setChecked(True);window.detection_sg_ms.setValue(12)
            window.pending_settings=window.get_settings()
            window.pending_detection_options=window.get_detection_options()
            worker=Worker(window.data,window.pending_settings,window.pending_detection_options)
            worker.report_ready.connect(window.set_detection_report);worker.done.connect(window.analysis_done)
            worker.failed.connect(self.fail);worker.run()
            self.assertEqual(window.table.rowCount(),4)
            self.assertEqual(window.events[0]['depth_metric'],'peak_prominence')
            target=Path(folder)/'review.csv'
            with patch.object(QtWidgets.QFileDialog,'getSaveFileName',return_value=(str(target),'CSV')):
                window.export_results()
            window.detector_profile.setCurrentIndex(window.detector_profile.findData('short'))
            window.events=[]
            with patch.object(QtWidgets.QFileDialog,'getOpenFileName',return_value=(str(target),'CSV')):
                window.import_review()
            self.assertEqual(window.detector_profile.currentData(),'mode7')
            self.assertEqual(window.detection_sg_ms.value(),12)
            self.assertTrue(window.detection_sg.isChecked())
            self.assertEqual(window.last_settings.reference_start,.6)
            self.assertEqual(len(window.events),4)
            self.assertEqual(window.detection_report['version'],'shared-particle-2')
            window.close();app.processEvents()


if __name__=='__main__':unittest.main()
