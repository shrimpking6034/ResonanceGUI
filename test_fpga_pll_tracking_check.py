import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal
from PyQt5.QtWidgets import QApplication

import resonance_gui
from fpga_pll_tracking_check import PLLTrackingCheckWorker
from fpga_registers import PLLUserParameters
from resonance_fpga_gui import FPGAMainWindow
from test_resonance_fpga_gui import FakeFPGA


class TrackingCheckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_stable_observation_then_capture_exit(self):
        p = PLLUserParameters(40600, 39600, 41600, 72, 80, cic_rate=8000)

        class FastStream:
            channel = 0
            dropped_local_batches = 0
            receiver = None
            clock = 0.

            def drain_stream(self, _):
                frequency = 40600. if self.clock < 2. else 41600.
                return [SimpleNamespace(channel=0, host_monotonic_s=self.clock,
                                        values=np.full(625, frequency), missing_packets=0,
                                        sequence_classification="contiguous")]

        class FastWorker(PLLTrackingCheckWorker):
            def _now(self):
                return self.controller.clock

            def _wait(self):
                self.controller.clock += .05

        worker = FastWorker(FastStream(), p)
        samples, errors = [], []
        worker.observation.connect(samples.append)
        worker.failed.connect(errors.append)
        worker.run()
        self.assertGreaterEqual(samples[0][0], 1.5)
        self.assertEqual(samples[0][1:], (40600., 0.))
        self.assertIn("capture boundary", errors[0])
        check = FastWorker(FastStream(), p)
        check.stop_after_ready = True
        check.run()
        self.assertEqual(check.ready_sample[1:], (40600., 0.))
        self.assertAlmostEqual(check.ready_rate_hz, 12500.)

        class UnderDelivery(FastStream):
            def drain_stream(self, limit):
                batches = super().drain_stream(limit)
                batches[0].values = np.full(300, 40600.)
                return batches

        check = FastWorker(UnderDelivery(), p)
        check.stop_after_ready = True
        errors = []
        check.failed.connect(errors.append)
        check.run()
        self.assertIsNone(check.ready_sample)
        self.assertIn("was not established", errors[0])

    def test_observation_and_explicit_recording_use_fresh_zero_and_separate_gates(self):
        class Initial(QThread):
            completed = pyqtSignal(object)
            failed = pyqtSignal(str)
            progress = pyqtSignal(str)

            def __init__(self, *args, **kwargs):
                super().__init__()

            def run(self):
                self.completed.emit(dict(frequency_hz=40500.,q=75.,low_hz=38000.,high_hz=42000.,
                                         original_frequency_hz=40500.,path="test"))

        class Tracking(QThread):
            observation = pyqtSignal(object)
            failed = pyqtSignal(str)

            def __init__(self, controller, parameters):
                super().__init__()
                self.parameters = parameters
                self.stopped = False
                self.fail = False
                self.ready_sample = None
                self.ready_rate_hz = None

            def run(self):
                if self.stop_after_ready:
                    self.ready_sample = (1.6,40500.,0.)
                    self.ready_rate_hz = 3051.
                    return
                self.observation.emit((1.6,40500.,0.))
                while not self.stopped:
                    if self.fail:
                        self.failed.emit("Frequency reached the PLL capture boundary")
                        return
                    self.msleep(5)

            def stop(self):
                self.stopped = True

        def fresh_calibration(window, *, start_tracking):
            self.assertTrue(start_tracking)
            window._start_pll_after_delay = True
            window._on_fpga_delay_calibrated(dict(delay_turns=.123, fine_step_turns=.004,
                center_hz=40500., drive_fraction=.4, error_counts=0.))
            return True

        class TunableFPGA(FakeFPGA):
            tracked_frequency = 40500.

            def drain_stream(self, limit=100):
                batches = super().drain_stream(limit)
                if self.tracking:
                    for batch in batches:
                        batch.values[:] = self.tracked_frequency
                return batches

        c = TunableFPGA()
        with tempfile.TemporaryDirectory() as folder, \
             patch.object(resonance_gui,"STATE_DIR",Path(folder)), \
             patch.object(FPGAMainWindow,"_connect_hardware",lambda window:setattr(window,"fpga",c)), \
             patch.object(FPGAMainWindow,"_start_fpga_delay_calibration",fresh_calibration), \
             patch("fpga_refinement_gui.InitialResonanceWorker",Initial), \
             patch("fpga_refinement_gui.PLLTrackingCheckWorker",Tracking):
            window = FPGAMainWindow()
            try:
                window.f_start_spin.setValue(38000.)
                window.f_stop_spin.setValue(42000.)
                window.pll_center_spin.setValue(40500.)
                self.assertEqual(window.pll_activation_strategy.currentData(), "optimized_peak")
                with patch.object(window,"start_fpga_peak_refinement") as peak:
                    window.tracking_check_btn.click()
                    deadline = time.monotonic()+2
                    while not getattr(window,"_tracking_check_samples", ()) and time.monotonic() < deadline:
                        self.app.processEvents()
                        time.sleep(.01)
                    peak.assert_not_called()
                self.assertTrue(window._auto_busy())
                self.assertFalse(window._pll_start_validated)
                self.assertTrue(c.tracking)
                self.assertAlmostEqual(c.delay_turns,.123)
                self.assertEqual(window.tabs.currentIndex(),2)
                self.assertEqual(window.plotter_freq_curve.yData.tolist(),[40500.])
                window.start_plotter(baseline=True)
                window.start_pingpong()
                self.assertIsNone(window.plotter_worker)
                self.assertFalse(window.pingpong_active)
                self.assertFalse(window.baseline_active)
                window.pll_enable_btn.setChecked(False)
                self.assertIsNone(window.fpga_tracking_check_worker)
                self.assertFalse(c.running)
                self.assertFalse(window._tracking_check_requested)
                self.assertTrue(window.tracking_check_btn.isEnabled())
                window.tracking_check_btn.click()
                deadline = time.monotonic()+2
                while window.fpga_tracking_check_worker is None and time.monotonic() < deadline:
                    self.app.processEvents()
                    time.sleep(.01)
                self.assertIsNotNone(window.fpga_tracking_check_worker)
                window.fpga_tracking_check_worker.fail = True
                deadline = time.monotonic()+2
                while window.fpga_tracking_check_worker is not None and time.monotonic() < deadline:
                    self.app.processEvents()
                    time.sleep(.01)
                self.assertFalse(window.pll_enable_btn.isChecked())
                self.assertFalse(c.running)
                self.assertIn("capture boundary",window.pll_locked_label.text())
                with patch("resonance_fpga_gui.QMessageBox.critical"):
                    window.pll_activation_strategy.setCurrentIndex(
                        window.pll_activation_strategy.findData("error_zero"))
                    window.pll_enable_btn.click()
                    deadline = time.monotonic()+2
                    while not (window.plotter_spool and window.plotter_spool.rows) and time.monotonic() < deadline:
                        self.app.processEvents()
                        time.sleep(.01)
                    self.assertIsNotNone(window.plotter_worker)
                    self.assertGreater(window.plotter_spool.rows,0)
                    self.assertTrue(c.running)
                    self.assertFalse(window.pll_activation_strategy.isEnabled())
                    self.assertAlmostEqual(c.delay_turns,.123)
                    self.assertFalse(window._pll_start_validated)
                    self.assertEqual(window.measurement_metadata["FPGA_PLL_delay_strategy"],"error_zero")
                    self.assertFalse(window.measurement_metadata["FPGA_PLL_amplitude_peak_confirmed"])
                    self.assertEqual(window.measurement_metadata["FPGA_PLL_error_zero_tracking_validation"]["center_hz"],40500.)
                    window.stop_plotter()
                    self.assertIsNone(window.plotter_worker)
                    self.assertTrue(window.pll_enable_btn.isChecked())
                    self.assertTrue(c.running and c.tracking)
                    self.assertAlmostEqual(c.delay_turns,.123)
                    window.start_plotter()
                    deadline = time.monotonic()+2
                    while not window.plotter_spool.rows and time.monotonic() < deadline:
                        self.app.processEvents()
                        time.sleep(.01)
                    self.assertGreater(window.plotter_spool.rows,0)
                    self.assertTrue(c.running and c.tracking)
                    c.tracked_frequency = 42000.
                    deadline = time.monotonic()+2
                    while window.plotter_worker is not None and time.monotonic() < deadline:
                        self.app.processEvents()
                        time.sleep(.01)
                    self.assertIsNone(window.plotter_worker)
                    self.assertFalse(c.running)
                    self.assertFalse(window.pll_enable_btn.isChecked())
                    self.assertTrue(window.pll_activation_strategy.isEnabled())
                    self.assertGreater(window.plotter_spool.rows,0)
                    self.assertIn("capture boundary",window.measurement_metadata["FPGA_PLL_recording_stop_reason"])
            finally:
                window.close()
