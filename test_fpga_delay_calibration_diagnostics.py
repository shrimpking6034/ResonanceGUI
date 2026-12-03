import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PyQt5.QtWidgets import QApplication, QMessageBox
from fpga_delay_calibration import refine_positive_error_zero, fine_zero_diagnostics, DelayCalibrationError
from fpga_registers import PLLUserParameters
from resonance_fpga_gui import FPGADelayCalibrationWorker, FPGAMainWindow
from test_resonance_fpga_gui import FakeFPGA
import resonance_gui as gui


class FastCalibration(FPGADelayCalibrationWorker):
    calls=0
    coarse_zero=.053
    fine_zero=.053
    fine_constant=None
    cancel_at=None
    def _measure_delay(self,delay):
        self.calls+=1
        if self.cancel_at==self.calls:
            self.stop(); self._check_calibration()
        zero=self.coarse_zero if self.calls<=16 else self.fine_zero
        if self.calls>16 and self.fine_constant is not None:
            return self.fine_constant,10.
        return float(3e7*np.sin(2*np.pi*(delay-zero))),10.


class MovingZeroCalibration(FastCalibration):
    """Replay the scale of the recorded broad/reverse shift, with a simulated fresh pass."""
    coarse_zero=.065
    fine_zero=.06925
    confirmation_zero=.07165
    recent_zero=.07250
    residual_zero=None
    stage=None

    def _local_zero_pass(self, measure, stage, *args, **kwargs):
        self.stage=stage
        try:
            return super()._local_zero_pass(measure,stage,*args,**kwargs)
        finally:
            self.stage=None

    def _measure_delay(self, delay):
        if self.calls < 16:
            return super()._measure_delay(delay)
        self.calls+=1
        if self.stage == "confirmation":
            zero=self.confirmation_zero
        elif self.stage == "local_recheck":
            zero=self.recent_zero
        elif self.calls == 50:
            zero=self.recent_zero if self.residual_zero is None else self.residual_zero
        else:
            zero=self.fine_zero
        return ((delay-zero+.5)%1-.5)*1e7,1000.


class CalibrationDiagnosticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.app=QApplication.instance() or QApplication([])

    def run_worker(self,worker_class=FastCalibration,**kwargs):
        c=FakeFPGA()
        p=PLLUserParameters(118000,117500,118500,140,80)
        with tempfile.TemporaryDirectory() as folder:
            w=worker_class(c,p,directory=folder)
            for k,v in kwargs.items(): setattr(w,k,v)
            errors=[];results=[]
            w.failed.connect(errors.append);w.completed.connect(results.append);w.run()
            log=json.loads(Path(w.diagnostic_path).read_text(encoding='utf-8'))
            self.assertFalse(c.running)
            if log['measurements']:
                self.assertTrue(Path(w.diagnostic_path).with_suffix('.csv').exists())
            return errors,results,log

    def test_shifted_zero_is_recovered_by_expansion(self):
        errors,results,log=self.run_worker(fine_zero=.08)
        self.assertEqual(errors,[])
        self.assertEqual(results[0]['fine_attempts'],2)
        self.assertAlmostEqual(results[0]['delay_turns'],.08,delta=1e-5)
        self.assertEqual(log['fine_attempts'][0]['diagnosis']['reason'],'no_crossing')
        self.assertEqual([len(a['delays']) for a in log['fine_attempts']],[17,33])
        self.assertEqual([a['sample_count'] for a in log['fine_attempts']],[256,512])
        self.assertTrue(log['accepted'])
        self.assertIsNotNone(log['verification'])

    def test_expanded_scan_can_cross_cyclic_boundary(self):
        errors,results,log=self.run_worker(coarse_zero=.997,fine_zero=.02)
        self.assertEqual(errors,[])
        self.assertEqual(len(log['fine_attempts']),2)
        self.assertGreater(log['fine_attempts'][-1]['delay_high_turns'],1.)
        self.assertAlmostEqual(results[0]['delay_turns'],.02,delta=1e-5)

    def test_failure_saves_all_attempts_and_reason(self):
        errors,results,log=self.run_worker(fine_zero=.4)
        self.assertFalse(results)
        self.assertEqual(len(log['fine_attempts']),3)
        self.assertFalse(log['accepted'])
        self.assertIn('영점이 없습니다',errors[0])
        self.assertIn('positive crossings=0',errors[0])
        self.assertEqual(log['fine_attempts'][-1]['diagnosis']['reason'],'no_crossing')

    def test_missing_response_keeps_noise_failure_distinct(self):
        errors,_,log=self.run_worker(fine_constant=2000.)
        self.assertIn('잡음과 구별',errors[0])
        self.assertEqual(log['fine_attempts'][-1]['diagnosis']['reason'],'low_span')

    def test_smooth_multi_point_response_does_not_require_large_adjacent_jump(self):
        x=np.linspace(0,.0625,17);y=np.linspace(-5000,5000,17)+100
        zero,_=refine_positive_error_zero(.03,x,y,noise_counts=100.)
        self.assertAlmostEqual(zero,.030625)

    def test_recorded_point_medians_at_drive_01_and_02_pass_local_fit(self):
        # Eight measured point medians around the last crossings in the user's
        # 20:17 and 20:21 logs; this does not replace a fresh hardware check.
        cases=[(80188.,[-436469,-294329.5,-155241.5,-18296.5,124470,263841,390243,535718]),
               (82270.,[-1068150.5,-792588.5,-527638.5,-241426.5,23073.5,292959.5,566921.,841553.5])]
        for noise,y in cases:
            x=np.arange(8)/256
            report=fine_zero_diagnostics(x,y,noise)
            self.assertEqual(report['reason'],'accepted')
            cross=report['positive_crossings'][0]
            self.assertFalse(cross['pair_above_legacy_threshold'])
            self.assertGreater(cross['fit']['r_squared'],.95)
            zero,_=refine_positive_error_zero(.014,x,y,noise)
            self.assertTrue(x[0]<zero<x[-1])

    def test_discontinuous_step_cannot_masquerade_as_positive_linear_zero(self):
        x=np.arange(17)/256;y=np.where(x<.03,-1e6,1e6)
        with self.assertRaises(DelayCalibrationError) as context:
            refine_positive_error_zero(.03,x,y,noise_counts=100.)
        self.assertEqual(context.exception.details['reason'],'unresolved_fit')

    def test_success_contains_fresh_reverse_order_confirmation(self):
        errors,results,log=self.run_worker()
        self.assertEqual(errors,[])
        confirmation=log['fine_attempts'][0]['confirmation']
        self.assertEqual(len(confirmation['errors']),9)
        self.assertEqual(confirmation['acquisition_order_turns'],confirmation['delays'][::-1])
        self.assertLessEqual(confirmation['shift_turns'],1/512)
        self.assertTrue(log['verification']['accepted'])

    def test_compact_zero_uses_two_fresh_passes_and_a_residual_before_accepting(self):
        errors,results,log=self.run_worker(prefer_compact_zero=True)
        self.assertEqual(errors,[])
        self.assertAlmostEqual(results[0]["delay_turns"],.053,delta=1e-5)
        self.assertEqual(results[0]["zero_validation_method"],"compact")
        compact=log["compact_zero"]
        self.assertTrue(compact["accepted"])
        self.assertTrue(compact["verification"]["accepted"])
        self.assertEqual(compact["initial"]["acquisition_order_turns"],
                         compact["confirmation"]["acquisition_order_turns"][::-1])
        self.assertEqual(log["fine_attempts"],[])
        self.assertEqual(len(log["measurements"]),35)

    def test_compact_missing_crossing_falls_back_to_full_calibration(self):
        errors,results,log=self.run_worker(prefer_compact_zero=True,fine_zero=.08)
        self.assertEqual(errors,[])
        self.assertFalse(log["compact_zero"]["accepted"])
        self.assertEqual(results[0]["zero_validation_method"],"reverse_confirmation")
        self.assertEqual(results[0]["fine_attempts"],2)
        self.assertAlmostEqual(results[0]["delay_turns"],.08,delta=1e-5)

    def test_short_local_recheck_can_recover_from_stale_fine_scan(self):
        errors,results,log=self.run_worker(MovingZeroCalibration)
        self.assertEqual(errors,[])
        result=results[0]
        self.assertEqual(result["zero_validation_method"],"local_recheck")
        self.assertEqual(result["fine_attempts"],1)
        self.assertAlmostEqual(result["delay_turns"],.07250)
        attempt=log["fine_attempts"][0]
        self.assertGreater(attempt["confirmation"]["shift_turns"],1/512)
        recent=attempt["local_recheck"]
        self.assertLess(recent["shift_turns"],1/512)
        self.assertEqual(len(recent["delays"]),7)
        self.assertTrue(log["verification"]["accepted"])
        self.assertAlmostEqual(log["verification"]["delay_turns"],.07250)
        self.assertEqual(len(log["measurements"]),50)

    def test_local_recheck_rejects_continued_movement_without_increasing_tolerance(self):
        errors,results,log=self.run_worker(MovingZeroCalibration,recent_zero=.075)
        self.assertFalse(results)
        self.assertIn("국소 재확인 실패",errors[0])
        self.assertIsNone(log["verification"])
        for attempt in log["fine_attempts"]:
            recent=attempt["local_recheck"]
            self.assertFalse(recent["accepted"])
            self.assertGreater(recent["shift_turns"],recent["shift_limit_turns"])

    def test_local_recheck_still_requires_independent_final_residual(self):
        errors,results,log=self.run_worker(MovingZeroCalibration,residual_zero=.076)
        self.assertFalse(results)
        self.assertIn("잔차",errors[0])
        self.assertTrue(log["fine_attempts"][0]["local_recheck"]["accepted"])
        self.assertFalse(log["verification"]["accepted"])

    def test_cancel_preserves_partial_measurements(self):
        errors,_,log=self.run_worker(cancel_at=19)
        self.assertIn('보정 중지',errors[0])
        self.assertEqual(len(log['measurements']),18)
        self.assertEqual(len(log['fine_attempts'][0]['errors']),2)
        self.assertFalse(log['accepted'])

    def test_raw_receiver_rejects_missing_packets(self):
        c=FakeFPGA();c.receiver=None
        c.drain_stream=lambda *args:[SimpleNamespace(channel=0,values=np.ones(256),missing_packets=1)]
        p=PLLUserParameters(118000,117500,118500,140,80)
        worker=FPGADelayCalibrationWorker(c,p)
        with self.assertRaisesRegex(RuntimeError,'연속성'):
            worker._median_error()

    def test_new_calibration_resets_old_success_and_failure_blocks_start(self):
        c=FakeFPGA()
        class Stub:
            def __init__(self):
                self.completed=SimpleNamespace(connect=lambda fn:None)
                self.failed=SimpleNamespace(connect=lambda fn:None)
                self.progress=SimpleNamespace(connect=lambda fn:None)
            def start(self): pass
            def isRunning(self): return False
        with tempfile.TemporaryDirectory() as folder, patch.object(gui,'STATE_DIR',Path(folder)), \
             patch.object(FPGAMainWindow,'_connect_hardware',lambda w:setattr(w,'fpga',c)), \
             patch('resonance_fpga_gui.FPGADelayCalibrationWorker',lambda *args:Stub()), \
             patch.object(QMessageBox,'warning',lambda *args:None):
            w=FPGAMainWindow()
            try:
                w._last_peak_refinement={'old':True};w._last_delay_calibration={'old':True}
                w.fpga_peak_label.setText('old success');w.fpga_peak_label.setToolTip('old log')
                w.pll_enable_btn.blockSignals(True);w.pll_enable_btn.setChecked(True);w.pll_enable_btn.blockSignals(False)
                self.assertTrue(w._start_fpga_delay_calibration(start_tracking=True))
                self.assertIn('이번 검증 대기',w.fpga_peak_label.text())
                self.assertEqual(w.fpga_peak_label.toolTip(),'')
                self.assertIsNone(w._last_peak_refinement)
                self.assertIsNone(w._last_delay_calibration)
                w.fpga_delay_worker=None
                w._on_fpga_delay_calibration_failed('fine scan failed')
                self.assertIn('미검증',w.fpga_peak_label.text())
                self.assertFalse(w.pll_enable_btn.isChecked())
                self.assertFalse(w._pll_start_validated)
                self.assertTrue(w._pll_validation_failed)
            finally:
                w.fpga_delay_worker=None;w.close()
