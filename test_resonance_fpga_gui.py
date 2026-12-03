import os
import time
import unittest
import csv
import tempfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PyQt5.QtWidgets import QApplication, QFileDialog, QMessageBox

from fpga_backend import FPGAController, StreamBatch
from fpga_transport import NetworkProfile
import resonance_gui as hf_module
from resonance_fpga_gui import FPGAMainWindow, FPGADelayCalibrationWorker


class FakeFPGA(FPGAController):
    def __init__(self):
        super().__init__(NetworkProfile())
        self.running = False
        self.tracking = False
        self.signal = "frequency"
        self.error_mode = False
        self.delay_turns = 0.0
        self.flat_error = False
        self.frequency = 118000.0
        self.next_batch = 0.0
        self.packet = 0
        self.stream_starts = 0
        self.stream_stops = 0

    def connect(self):
        return "SMR Controller Host Ready\nRunning version test"

    def disconnect(self):
        self.running = False

    def write_named(self, name, value):
        if name == "delay":
            self.delay_turns = value / (2**32 - 1)
        return "wrote"

    def start_stream(self, *, signal="frequency"):
        self.signal = signal
        self.stream_starts += 1

    def stop_stream(self):
        self.stream_stops += 1

    def apply_verified_sweep_preset(self, minimum_hz, maximum_hz, drive_fraction):
        self.running = False
        self.frequency = minimum_hz
        self.error_mode = False

    def apply_parameters(self, parameters, **kwargs):
        self.running = False
        self.frequency = parameters.frequency_hz
        self.last_parameters = parameters
        self.error_mode = parameters.mode.signal_of_interest == 1
        self.delay_turns = parameters.pll_delay_turns

    def set_fixed_frequency(self, frequency_hz):
        self.frequency = frequency_hz

    def start_fixed(self, **kwargs):
        self.running = True
        self.tracking = False
        if self.last_parameters is not None:
            self.last_parameters = replace(
                self.last_parameters, mode=replace(self.last_parameters.mode, run=True,
                                                   run_nco_at_fixed_frequency=True))

    def start_tracking(self, **kwargs):
        self.running = True
        self.tracking = True
        self.last_parameters = replace(
            self.last_parameters, mode=replace(self.last_parameters.mode, run=True,
                                               run_nco_at_fixed_frequency=False))

    def restart_all_plls(self):
        pass

    def stop_output(self):
        self.running = False
        self.tracking = False
        if self.last_parameters is not None:
            self.last_parameters = replace(
                self.last_parameters, mode=replace(self.last_parameters.mode, run=False))

    def drain_stream(self, max_batches=100):
        if not self.running or time.monotonic() < self.next_batch:
            return []
        self.next_batch = time.monotonic() + 0.01
        self.packet += 1
        if self.signal == "signed" and self.error_mode:
            raw_error = (0.0 if self.flat_error else
                         np.sin(2*np.pi*(self.delay_turns - 0.053))
                         * 30_000_000 + 5 * (self.frequency - 118000))
            words = np.full(128, raw_error, float)
        elif self.signal == "signed":
            q = 150.0
            z = 1000 + 40000 / (1 + 1j*2*q*(self.frequency-118000)/118000)
            words = np.tile([z.real, z.imag], 64).astype(float)
        else:
            words = np.full(128, 118000.0, float)
        return [StreamBatch(0, 0, self.packet, "header_unverified", 0,
                            time.monotonic(), words)]


class SameLayoutFPGATests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        # These legacy tests exercise error calibration/streaming in isolation.
        # The complete new startup gate is covered by test_fpga_initial_resonance.
        def legacy_start(window):
            window._pll_start_validated=True
            if window.fpga_auto_delay_check.isChecked():
                return window._start_fpga_delay_calibration(start_tracking=True)
            window._start_fpga_closed_loop()
            return True
        startup_patch=patch.object(FPGAMainWindow,"start_pll_preflight",legacy_start)
        startup_patch.start()
        self.addCleanup(startup_patch.stop)
        original_build=FPGAMainWindow._build_refinement_controls
        def build_without_hardware_refinement(window,group):
            original_build(window,group)
            window.fpga_peak_auto_check.setChecked(False)
        refinement_patch=patch.object(FPGAMainWindow,"_build_refinement_controls",build_without_hardware_refinement)
        refinement_patch.start()
        self.addCleanup(refinement_patch.stop)
        self.state_temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.state_temp.cleanup)
        # Hardware-free calibration tests must not pollute real diagnostics.
        calibration_patch=patch('resonance_fpga_gui.FPGADelayCalibrationWorker',
            lambda controller,parameters:FPGADelayCalibrationWorker(controller,parameters,
                directory=Path(self.state_temp.name)/'diagnostics'))
        calibration_patch.start()
        self.addCleanup(calibration_patch.stop)
        self.state_patch = patch.object(hf_module, "STATE_DIR",
                                        Path(self.state_temp.name))
        self.state_patch.start()
        self.addCleanup(self.state_patch.stop)

    def test_pi_multiplier_stages_without_writes_and_requires_restart(self):
        fake = FakeFPGA()
        with patch.object(FPGAMainWindow, "_connect_hardware",
                          lambda window: setattr(window, 'fpga', fake)):
            window = FPGAMainWindow()
        try:
            self.assertEqual(window.fpga_pi_scale_spin.value(), 1.)
            self.assertIn('fpga_pi_scale_spin', window._settings_widgets())
            fake.apply_parameters(window._fpga_parameters())
            fake.start_tracking()
            window.pll_enable_btn.blockSignals(True)
            window.pll_enable_btn.setChecked(True)
            window.pll_enable_btn.blockSignals(False)
            with patch.object(fake, 'write_named', wraps=fake.write_named) as writes:
                window.fpga_pi_scale_spin.setValue(1.5)
                writes.assert_not_called()
            self.assertEqual(fake.last_parameters.pi_gain_scale, 1.)
            self.assertEqual(window._fpga_parameters().pi_gain_scale, 1.5)
            self.assertIn('PLL 재시작 필요', window.pll_locked_label.text())
            with patch.object(QMessageBox, 'warning') as warning:
                window.measure_fpga_step_response()
                warning.assert_called_once()
            self.assertIsNone(window.fpga_response_worker)
            window._last_step_response = SimpleNamespace(bandwidth_hz=5., tau_s=.03, accepted=True)
            p = fake.last_parameters
            window._last_step_response_context = dict(target_bandwidth_hz=p.loop_bandwidth_hz,
                center_frequency_hz=p.frequency_hz, base_delay_turns=p.pll_delay_turns,
                cic_rate=p.cic_rate, cic_bit_shift=p.cic_bit_shift, agc_enabled=p.mode.enable_agc,
                drive_fraction=p.drive_amplitude_fraction, resonator_q=p.resonator_q, pi_gain_scale=1.)
            self.assertEqual(window._capture_measurement_metadata(False)['FPGA_PLL_measured_closed_loop_bandwidth_Hz'], 5.)
            fake.last_parameters = replace(p, pi_gain_scale=1.5)
            self.assertTrue(np.isnan(window._capture_measurement_metadata(False)['FPGA_PLL_measured_closed_loop_bandwidth_Hz']))
        finally:
            window.close()

    def test_step_report_uses_capture_settings_and_does_not_call_fit_target_success(self):
        from dataclasses import asdict
        fake = FakeFPGA()
        with patch.object(FPGAMainWindow, "_connect_hardware",
                          lambda window: setattr(window, 'fpga', fake)):
            window = FPGAMainWindow()
        try:
            window.pll_target_bw_spin.setValue(160.)
            p = window._fpga_parameters()
            fake.apply_parameters(p)
            t = np.arange(0., 3., .001)
            y = np.full_like(t, p.frequency_hz)
            mask = (t >= .5) & (t < 2.2)
            y[mask] += 1-np.exp(-(t[mask]-.5)/.03)
            y[t >= 2.2] += np.exp(-(t[t >= 2.2]-2.2)/.03)
            payload = dict(time_s=t, frequency_hz=y, step_time_s=.5, restore_time_s=2.2,
                delay_step_turns=.0005, base_delay_turns=p.pll_delay_turns,
                applied_parameters=asdict(p), segment=np.full(len(t),'test'))
            fake.last_parameters = replace(p, pi_gain_scale=1.5)
            with patch('resonance_fpga_gui.save_step_response', return_value=('test.csv','test.json','test.png')) as save, \
                 patch.object(window, '_finish_fpga_step_response_worker'), \
                 patch.object(QMessageBox, 'warning') as warning, \
                 patch.object(QMessageBox, 'information') as information:
                window._on_fpga_step_response(payload)
            metadata = save.call_args.args[5]
            self.assertEqual(metadata['pi_gain_scale'], 1.)
            self.assertTrue(metadata['bandwidth_assessment']['model_accepted'])
            self.assertFalse(metadata['bandwidth_assessment']['target_bandwidth_met'])
            self.assertIn('목표 BW 미달성', window.fpga_step_response_label.text())
            warning.assert_called_once()
            information.assert_not_called()
        finally:
            window.close()

    def test_sweep_and_plotter_use_original_layout(self):
        fake = FakeFPGA()
        dialogs = []
        def connect(window):
            window.fpga = fake
            window.status_label.setText("FPGA test connected")
        with patch.object(FPGAMainWindow, "_connect_hardware", connect):
            window = FPGAMainWindow()
        try:
            self.assertEqual(window.tabs.count(), 8)
            self.assertEqual(window.tabs.tabText(window.parameter_tab_index), '⑦ Parameter Sweep')
            self.assertEqual(window.pll_order_spin.value(), 1)
            self.assertFalse(window.input_range_spins[0].isEnabled())
            window.f_start_spin.setValue(117000)
            window.f_stop_spin.setValue(119000)
            window.n_points_spin.setValue(10)
            window.sweep_samples_spin.setValue(64)
            window.run_sweep()
            deadline = time.monotonic() + 10
            while window.sweep_worker.isRunning() and time.monotonic() < deadline:
                self.app.processEvents()
                time.sleep(0.01)
            self.app.processEvents()
            self.assertEqual(len(window.sweep_metadata["freqs"]), 10)
            with tempfile.TemporaryDirectory() as directory:
                sweep_path = Path(directory) / "sweep.csv"
                with patch.object(QFileDialog, "getSaveFileName",
                                  return_value=(str(sweep_path), "CSV Files (*.csv)")):
                    window.export_sweep_csv()
                with sweep_path.open(encoding="utf-8-sig", newline="") as handle:
                    sweep_rows = list(csv.reader(handle))
                self.assertIn("Amplitude_R_counts", sweep_rows[2])
            window.pll_center_spin.setValue(118000)
            window.pll_range_spin.setValue(1000)
            window.pll_q_spin.setValue(150)
            window.fpga_pll_delay_spin.setValue(0.125)
            window.fpga_cic_rate_spin.setValue(8192)
            self.assertAlmostEqual(window.plotter_rate_spin.value(), 100e6 / 8192,
                                   places=1)
            window.fpga_cic_rate_spin.setValue(16384)
            window.fpga_cic_shift_spin.setValue(20)
            window.fpga_agc_check.setChecked(True)
            window.fpga_auto_delay_check.setChecked(False)
            with patch.object(QMessageBox, "critical",
                              lambda _parent, title, message: dialogs.append((title, message))):
                window.pll_enable_btn.setChecked(True)
            self.assertEqual(dialogs, [])
            self.assertFalse(fake.last_parameters.mode.run_nco_at_fixed_frequency)
            self.assertTrue(fake.last_parameters.mode.enable_agc)
            self.assertEqual(fake.last_parameters.pll_delay_turns, 0.125)
            self.assertEqual(fake.last_parameters.cic_rate, 16384)
            self.assertEqual(fake.last_parameters.cic_bit_shift, 20)
            deadline = time.monotonic() + 0.9
            while time.monotonic() < deadline:
                self.app.processEvents()
                time.sleep(0.01)
            self.assertGreater(window.received_sample_count, 128)
            self.assertEqual(window.measurement_metadata["Backend"],
                             "SMR FPGA channel A")
            self.assertEqual(window.measurement_metadata["FPGA_PLL_gain_formula"],
                             "LabVIEW VI frequency-and-CIC-dependent")
            self.assertGreater(window.measurement_metadata["FPGA_PLL_gain_integral_word"], 0)
            self.assertIn("적용 BW", window.pll_locked_label.text())
            applied_bw = fake.last_parameters.loop_bandwidth_hz
            window.pll_target_bw_spin.setValue(applied_bw + 5)
            self.assertIn("PLL 재시작 필요", window.pll_locked_label.text())
            self.assertEqual(window.measurement_metadata["PLL_target_bandwidth_Hz"], applied_bw)
            self.assertTrue(np.isnan(window.log_pll_locked[-1]))
            self.assertTrue(np.isnan(window.log_pll_target_phase[-1]))
            self.assertTrue(np.isnan(window.measurement_metadata["Demod_stream_rate_Hz_actual"]))
            with patch.object(QMessageBox, "critical",
                              lambda _parent, title, message: dialogs.append((title, message))):
                window.start_baseline_test()
                deadline = time.monotonic() + 1.2
                while time.monotonic() < deadline:
                    self.app.processEvents()
                    time.sleep(0.01)
            self.assertEqual(dialogs, [])
            self.assertGreater(window.received_sample_count, 128)
            self.assertTrue(window.baseline_active)
            window.stop_baseline_test()
            with patch.object(window, "_write_pressure_pair") as write, \
                 patch.object(window, "start_plotter") as start_plotter, \
                 patch.object(window, "zero_daq_channels"):
                window.pp_start_btn.click()
                self.assertTrue(window.pingpong_active)
                self.assertTrue(window.pressure_apply_btn.isEnabled())
                write.assert_not_called()
                start_plotter.assert_not_called()
                window.stop_pingpong()
        finally:
            window.close()

    def test_plotter_restarts_while_pll_keeps_tracking(self):
        fake = FakeFPGA()
        def connect(window):
            window.fpga = fake
        with patch.object(FPGAMainWindow, "_connect_hardware", connect):
            window = FPGAMainWindow()
        try:
            window.fpga_auto_delay_check.setChecked(False)
            window.pll_center_spin.setValue(118000)
            window.pll_enable_btn.setChecked(True)
            deadline = time.monotonic() + 1.5
            while window.received_sample_count == 0 and time.monotonic() < deadline:
                self.app.processEvents()
                time.sleep(0.01)
            self.assertGreater(window.received_sample_count, 0)
            window.stop_plotter()
            self.assertTrue(fake.running)
            self.assertTrue(fake.tracking)
            stops = fake.stream_stops
            starts = fake.stream_starts
            window.live_frequency_curve.setVisible(False)
            window.live_particle_plot.setXRange(262, 271, padding=0)
            window.live_savgol_enabled.setChecked(True)
            window.start_plotter()
            deadline = time.monotonic() + 1.5
            while window.received_sample_count == 0 and time.monotonic() < deadline:
                self.app.processEvents()
                time.sleep(0.01)
            self.assertGreater(fake.stream_stops, stops)
            self.assertGreater(fake.stream_starts, starts)
            self.assertGreater(window.received_sample_count, 0)
            self.assertTrue(fake.tracking)
            self.assertTrue(window.live_frequency_curve.isVisible())
            self.assertTrue(window.live_filtered_frequency_curve.isVisible())
            self.assertLess(window.live_particle_plot.viewRange()[0][0], 1)
            self.assertGreater(len(window.live_frequency_curve.getData()[0]), 0)
            self.assertGreater(len(window.live_filtered_frequency_curve.getData()[0]), 0)
        finally:
            window.close()

    def test_live_residual_is_aligned_and_display_only(self):
        from live_savgol import filter_frequency_ms
        with patch.object(FPGAMainWindow, "_connect_hardware", lambda w: None):
            window = FPGAMainWindow()
        try:
            window.live_savgol_enabled.setChecked(False)
            window.live_residual_enabled.setChecked(True)
            self.assertTrue(window.live_savgol_window_ms_spin.isEnabled())
            self.assertFalse(window.live_savgol_enabled.isChecked())
            t = np.linspace(0, 1, 1001)
            f = 38000 + t + .1 * np.sin(2 * np.pi * 70 * t)
            window.analysis_t = t.tolist()
            window.analysis_f = f.tolist()
            for name, values in [('plot_t', t), ('plot_f', f), ('plot_R', t*0),
                                 ('plot_theta', t*0), ('plot_x', t*0), ('plot_y', t*0)]:
                setattr(window, name, values.tolist())
            with patch.object(window, '_update_live_particle_markers'):
                window._refresh_plotter_ui(1.)
            expected, n = filter_frequency_ms(t, f, True,
                                               window.live_savgol_window_ms_spin.value(), 4)
            tx, residual = window.live_residual_curve.getData()
            np.testing.assert_array_equal(tx, t[n//2:-(n//2)])
            np.testing.assert_allclose(residual, (f-expected)[n//2:-(n//2)])
            np.testing.assert_array_equal(window.plot_f, f)
            window.live_savgol_order_spin.setValue(3)
            updated, n = filter_frequency_ms(t, f, True,
                                              window.live_savgol_window_ms_spin.value(), 3)
            tx, residual = window.live_residual_curve.getData()
            np.testing.assert_array_equal(tx, t[n//2:-(n//2)])
            np.testing.assert_allclose(residual, (f-updated)[n//2:-(n//2)])
            window.live_savgol_window_ms_spin.setValue(20.0)
            updated, n = filter_frequency_ms(t, f, True, 20.0, 3)
            tx, residual = window.live_residual_curve.getData()
            np.testing.assert_array_equal(tx, t[n//2:-(n//2)])
            np.testing.assert_allclose(residual, (f-updated)[n//2:-(n//2)])
            window.live_residual_enabled.setChecked(False)
            self.assertTrue(window.live_residual_plot.isHidden())
            self.assertFalse(window.live_savgol_window_ms_spin.isEnabled())
        finally:
            window.close()

    def test_raw_error_scan_uses_vi_signal_and_stops_output(self):
        fake = FakeFPGA()
        def connect(window):
            window.fpga = fake
            window.status_label.setText("FPGA test connected")
        with patch.object(FPGAMainWindow, "_connect_hardware", connect):
            window = FPGAMainWindow()
        try:
            window.last_resonance_fit = SimpleNamespace(
                f0_hz=118000.0, linewidth_hz=40.0)
            window.pll_center_spin.setValue(118000)
            window.pll_range_spin.setValue(200)
            window.calibrate_pll_phase_detector()
            deadline = time.monotonic() + 8
            while window.fpga_error_worker.isRunning() and time.monotonic() < deadline:
                self.app.processEvents()
                time.sleep(0.01)
            self.app.processEvents()
            self.assertFalse(window.fpga_error_worker.isRunning())
            self.assertEqual(fake.signal, "signed")
            self.assertEqual(fake.last_parameters.mode.signal_of_interest, 1)
            self.assertFalse(fake.running)
            self.assertIn("counts/Hz", window.pll_design_label.text())
        finally:
            window.close()

    def test_pll_start_calibrates_positive_error_zero_then_tracks(self):
        fake = FakeFPGA()
        dialogs = []
        def connect(window):
            window.fpga = fake
            window.status_label.setText("FPGA test connected")
        with patch.object(FPGAMainWindow, "_connect_hardware", connect):
            window = FPGAMainWindow()
        try:
            window.pll_center_spin.setValue(118000)
            window.pll_range_spin.setValue(500)
            window.pll_q_spin.setValue(140)
            window.drive_v_spin.setValue(0.005)
            with patch.object(QMessageBox, "critical",
                              lambda _parent, title, message: dialogs.append((title, message))), patch.object(
                                  QMessageBox, "warning",
                                  lambda _parent, title, message: dialogs.append((title, message))):
                window.pll_enable_btn.setChecked(True)
                deadline = time.monotonic() + 12
                while not fake.tracking and time.monotonic() < deadline:
                    self.app.processEvents()
                    time.sleep(0.01)
                self.app.processEvents()
            self.assertEqual(dialogs, [])
            self.assertTrue(fake.tracking)
            self.assertTrue(window.pll_enable_btn.isChecked())
            self.assertAlmostEqual(window.fpga_pll_delay_spin.value(), 0.053, delta=0.003)
            self.assertAlmostEqual(window._last_delay_calibration["fine_step_turns"], 1 / 256)
            self.assertAlmostEqual(window._last_delay_calibration["coarse_delay_turns"], 0.053,
                                   delta=0.003)
            # This test bypasses resonance/peak preflight. Error calibration
            # alone must no longer inherit old validation and start recording.
            self.assertIsNone(window.plotter_worker)
            metadata=window._capture_measurement_metadata(False)
            self.assertTrue(metadata["FPGA_PLL_delay_auto_calibrated"])
            self.assertFalse(metadata["FPGA_PLL_start_validated"])
        finally:
            window.close()

    def test_missing_error_response_keeps_pll_off(self):
        fake = FakeFPGA()
        fake.flat_error = True
        dialogs = []
        def connect(window):
            window.fpga = fake
            window.status_label.setText("FPGA test connected")
        with patch.object(FPGAMainWindow, "_connect_hardware", connect):
            window = FPGAMainWindow()
        try:
            window.pll_center_spin.setValue(118000)
            window.pll_q_spin.setValue(140)
            with patch.object(QMessageBox, "warning",
                              lambda _parent, title, message: dialogs.append((title, message))):
                window.pll_enable_btn.setChecked(True)
                deadline = time.monotonic() + 12
                while window.fpga_delay_worker is not None and time.monotonic() < deadline:
                    self.app.processEvents()
                    time.sleep(0.01)
                self.app.processEvents()
            self.assertFalse(window.pll_enable_btn.isChecked())
            self.assertFalse(fake.tracking)
            self.assertFalse(fake.running)
            self.assertTrue(dialogs)
        finally:
            window.close()

    def test_cancel_delay_calibration_does_not_start_tracking(self):
        fake = FakeFPGA()
        def connect(window):
            window.fpga = fake
            window.status_label.setText("FPGA test connected")
        with patch.object(FPGAMainWindow, "_connect_hardware", connect):
            window = FPGAMainWindow()
        try:
            window.pll_center_spin.setValue(118000)
            window.pll_q_spin.setValue(140)
            window.pll_enable_btn.setChecked(True)
            self.app.processEvents()
            self.assertTrue(window.fpga_delay_worker.isRunning())
            window.pll_enable_btn.setChecked(False)
            self.app.processEvents()
            self.assertFalse(fake.tracking)
            self.assertFalse(fake.running)
            self.assertFalse(window.pll_enable_btn.isChecked())
        finally:
            window.close()


if __name__ == "__main__":
    unittest.main()
