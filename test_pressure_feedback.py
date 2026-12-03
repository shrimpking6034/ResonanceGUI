import json
import math
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from dataclasses import replace
from unittest.mock import MagicMock, patch
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtWidgets import QApplication

from pressure_feedback import (PressureFeedbackSettings, DifferentialPressureController,
                               PressureFault)
from pressure_feedback_worker import PressureFeedbackWorker
from camera_link import DirectionHistory
import resonance_gui as gui
from particle_review_core import pressure_changes, load_raw
import pandas as pd


def volts(kpa):
    return 1 + (kpa - 1) * 4 / 899


class ControllerTests(unittest.TestCase):
    def test_bumpless_start_common_voltage_and_slew(self):
        cfg = PressureFeedbackSettings(base_v=1, target_kpa=15)
        c = DifferentialPressureController(cfg, (1.02, .98))
        result = c.step(volts(100), volts(95), 0, 0)
        self.assertAlmostEqual(result["ao0_v"], 1.02)
        self.assertAlmostEqual(result["ao1_v"], .98)
        previous = c.u
        for i in range(1, 101):
            result = c.step(volts(100), volts(95), i * .2, i * .2)
            if result:
                self.assertAlmostEqual((result["ao0_v"] + result["ao1_v"]) / 2, 1)
                self.assertLessEqual(abs(c.u - previous), cfg.output_slew_v_s * .6 + 1e-8)
                previous = c.u
        self.assertEqual(c.reference, 15)

    def test_simulated_asymmetry_lag_and_drift_both_signs(self):
        for target in (2, 5, 10, 15, -2, -5, -10, -15, 0):
            with self.subTest(target=target):
                cfg = PressureFeedbackSettings(base_v=1, target_kpa=target)
                c = DifferentialPressureController(cfg, (1, 1))
                dp = 1.2
                for i in range(1501):
                    t = i * .2
                    # Different from nominal gain; a slow external offset drift.
                    desired = 84 * c.u + 1.2 + .001 * t
                    dp += (1-math.exp(-.2/.6)) * (desired-dp)
                    noisy = dp + .005 * math.sin(i)
                    c.step(volts(100+noisy/2), volts(100-noisy/2), t, t)
                self.assertLessEqual(abs(dp-target), .12)
                self.assertAlmostEqual(sum(c.pair), 2)

    def test_invalid_stale_and_duplicate_do_not_integrate(self):
        c = DifferentialPressureController(PressureFeedbackSettings(1, 5), (1, 1))
        c.step(volts(100), volts(100), 1, 1)
        before = (c.integral, c.u, c.reference)
        self.assertIsNone(c.step(volts(100), volts(100), 1, 1.1))
        self.assertEqual((c.integral, c.u, c.reference), before)
        for raw, sample, now in ((0, 1.2, 1.2), (float("nan"), 1.2, 1.2),
                                 (volts(100), 1, 2.1), (volts(100), 3, 2)):
            with self.assertRaises(PressureFault):
                c.step(raw, volts(100), sample, now)
        self.assertEqual((c.integral, c.u, c.reference), before)

    def test_overpressure_requests_zero_and_calibration_is_applied(self):
        cfg = PressureFeedbackSettings(1, 5, a_gain=1.01, a_offset_kpa=-1, b_offset_kpa=.5)
        pa, pb = cfg.pressures(volts(100), volts(100))
        self.assertAlmostEqual(pa, 100)
        self.assertAlmostEqual(pb, 100.5)
        with self.assertRaises(PressureFault) as raised:
            cfg.pressures(volts(250), volts(100))
        self.assertTrue(raised.exception.zero)

    def test_limits_antiwindup_and_unreachable_target_fault(self):
        cfg = PressureFeedbackSettings(1, 15, max_delta_v=.01, saturation_s=2,
                                      ki_v_per_kpa_s=.5)
        c = DifferentialPressureController(cfg, (1, 1))
        integral_values = []
        with self.assertRaises(PressureFault):
            for i in range(100):
                c.step(volts(100), volts(100), i*.5, i*.5)
                self.assertLessEqual(abs(c.u), .01)
                integral_values.append(c.integral)
        self.assertLess(max(map(abs, integral_values)), .1)
        with self.assertRaises(ValueError):
            DifferentialPressureController(cfg, (.9, .9))
        with self.assertRaises(ValueError):
            replace(cfg, ki_v_per_kpa_s=-1).validate()
        self.assertAlmostEqual(replace(cfg, base_v=.001).differential_limit_v, .002)

    def test_excursion_between_output_updates_breaks_stable_dwell(self):
        c = DifferentialPressureController(PressureFeedbackSettings(1, 5), (1, 1))
        for i in range(16):
            c.step(volts(105), volts(100), i*.2, i*.2)
        self.assertIsNotNone(c.stable_since)
        c.step(volts(106), volts(100), 3.2, 3.2)
        self.assertIsNone(c.stable_since)
        result = c.step(volts(105), volts(100), 3.6, 3.6)
        self.assertFalse(result["stable"])


class FakeAOTask:
    def __init__(self, callback=None):
        self.ao_channels = MagicMock()
        self.writes = []
        self.callback = callback
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.closed = True

    def write(self, values, **kwargs):
        self.writes.append(tuple(values))
        if self.callback:
            self.callback(self, values)


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "pressure.jsonl"

    def tearDown(self):
        self.tmp.cleanup()

    def worker(self, task, **settings):
        self.factory = MagicMock(return_value=task)
        return PressureFeedbackWorker(PressureFeedbackSettings(1, 5, **settings),
            (1, 1), ("Fake/ao0", "Fake/ao1"), self.factory, self.path)

    def test_single_task_stop_latch_rejects_late_samples_and_zero_is_last(self):
        task = FakeAOTask()
        worker = self.worker(task)
        task.callback = lambda task, values: worker.stop(zero=True) if values != [0., 0.] else None
        worker.submit_sample(volts(100), volts(100), time.monotonic())
        worker.run()
        worker.submit_sample(volts(110), volts(100), time.monotonic())
        self.factory.assert_called_once()
        self.assertEqual(task.writes, [(1., 1.), (0., 0.)])
        self.assertTrue(task.closed)
        self.assertTrue(worker.output_known)
        events = [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(events[-1]["event"], "stop")
        self.assertTrue(events[-1]["zero_requested"])
        self.assertIn("sample", [event["event"] for event in events])

    def test_no_zero_on_normal_disable_but_stale_sensor_faults(self):
        task = FakeAOTask()
        worker = self.worker(task, stale_s=.12, update_s=.05)
        worker.submit_sample(volts(100), volts(100), time.monotonic())
        worker.run()
        self.assertIn("지연", worker.error)
        self.assertEqual(task.writes, [(1., 1.)])
        self.assertTrue(task.closed)

    def test_pressure_limit_and_write_failure_attempt_zero(self):
        for fail_zero in (False, True):
            with self.subTest(fail_zero=fail_zero):
                self.path.unlink(missing_ok=True)
                task = FakeAOTask()
                def fail(task, values):
                    if values != [0., 0.] or fail_zero:
                        raise RuntimeError("fake AO failure")
                task.callback = fail
                worker = self.worker(task)
                worker.submit_sample(volts(100), volts(100), time.monotonic())
                worker.run()
                self.assertEqual(task.writes[-1], (0., 0.))
                self.assertEqual(worker.output_known, not fail_zero)
                self.assertIn("fake AO failure", worker.error)
        self.path.unlink()
        task = FakeAOTask()
        worker = self.worker(task)
        worker.submit_sample(volts(250), volts(100), time.monotonic())
        worker.run()
        self.assertEqual(task.writes, [(0., 0.)])
        self.assertIn("상한", worker.error)

    def test_stop_during_inflight_write_cannot_be_followed_by_correction(self):
        entered = threading.Event()
        release = threading.Event()
        def block(task, values):
            if values != [0., 0.]:
                entered.set()
                self.assertTrue(release.wait(1))
        task = FakeAOTask(block)
        worker = self.worker(task)
        worker.submit_sample(volts(100), volts(100), time.monotonic())
        worker.start()
        self.assertTrue(entered.wait(1))
        stopper = threading.Thread(target=lambda: worker.stop(zero=True))
        stopper.start()
        release.set()
        stopper.join(1)
        self.assertTrue(worker.wait(2000))
        self.assertEqual(task.writes[-1], (0., 0.))
        self.assertEqual(len(task.writes), 2)


class FeedbackIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.patches = [patch.object(gui, "STATE_DIR", Path(self.tmp.name)),
                        patch.object(gui.MainWindow, "_connect_hardware"),
                        patch.object(gui, "nidaqmx", None)]
        for item in self.patches:
            item.start()
        self.w = gui.MainWindow()

    def tearDown(self):
        self.w.close()
        self.app.processEvents()
        for item in reversed(self.patches):
            item.stop()
        self.tmp.cleanup()

    def prepare(self):
        self.task = FakeAOTask()
        self.driver = MagicMock()
        self.driver.Task.return_value = self.task
        self.w.pp_base_v_spin.setValue(1)
        with patch.object(gui, "nidaqmx", self.driver):
            self.w._apply_pressure_base()
        self.w.pressure_monitor_btn.blockSignals(True)
        self.w.pressure_monitor_btn.setChecked(True)
        self.w.pressure_monitor_btn.blockSignals(False)
        self.w.pressure_worker = MagicMock()
        self.w.pressure_worker.isRunning.return_value = True
        self.w._pressure_sample(volts(100), volts(100), time.monotonic())

    def test_disconnected_start_is_rejected_without_a_worker(self):
        with patch.object(gui.QMessageBox, "warning") as warn:
            self.w._start_pressure_feedback()
        warn.assert_called_once()
        self.assertFalse(self.w._pressure_feedback_busy())

    def test_owner_conflicts_stopped_queued_signals_and_zero(self):
        self.prepare()
        with patch.object(gui, "nidaqmx", self.driver):
            self.w._start_pressure_feedback()
        worker = self.w.pressure_feedback_worker
        self.assertIsNotNone(worker)
        self.assertFalse(self.w._write_pressure_pair(2, 1))
        with patch.object(gui.QMessageBox, "warning") as warn:
            self.w.start_pingpong()
            self.w.start_auto_sweep()
        self.assertEqual(warn.call_count, 2)
        self.assertFalse(self.w.pressure_apply_btn.isEnabled())
        self.assertTrue(self.w.zero_daq_channels())
        self.assertFalse(self.w._pressure_feedback_busy())
        self.assertTrue(all(value == 0 for value in self.w.pressure_commands.values()))
        # Queued stale signals from an old session cannot overwrite the zero.
        self.w._pressure_feedback_applied(worker, dict(ao0_v=2, ao1_v=1))
        self.w._pressure_feedback_applied(None, dict(ao0_v=2, ao1_v=1))
        self.app.processEvents()
        self.assertTrue(all(value == 0 for value in self.w.pressure_commands.values()))
        self.assertTrue(self.w.pressure_apply_btn.isEnabled())

    def test_normal_disable_holds_and_monitor_failure_is_a_fault(self):
        self.prepare()
        with patch.object(gui, "nidaqmx", self.driver):
            self.w._start_pressure_feedback()
        self.assertTrue(self.w._stop_pressure_feedback())
        self.assertEqual(tuple(self.w.pressure_commands.values()), (1., 1.))
        with patch.object(gui, "nidaqmx", self.driver):
            self.w._start_pressure_feedback()
        self.w._pressure_failed("fake sensor disconnect")
        self.assertFalse(self.w._pressure_feedback_busy())
        self.assertIn("FAULT", self.w.pressure_feedback_status.text())
        self.assertIn("fake sensor disconnect", self.w.pressure_feedback_status.text())
        self.assertEqual(tuple(self.w.pressure_commands.values()), (1., 1.))

    def test_settings_restore_never_starts_control(self):
        self.w.pressure_target_kpa_spin.setValue(12)
        self.w.pp_base_v_spin.setValue(.9)
        self.w.pressure_a_offset_spin.setValue(1.25)
        self.w.pressure_calibration_name.setText("reference-20261028")
        self.w._save_last_settings()
        other = gui.MainWindow()
        try:
            self.assertEqual(other.pressure_target_kpa_spin.value(), 12)
            self.assertEqual(other.pressure_a_offset_spin.value(), 1.25)
            self.assertEqual(other.pressure_calibration_name.text(), "reference-20261028")
            self.assertFalse(other._pressure_feedback_busy())
            self.assertTrue(all(value == 0 for value in other.pressure_commands.values()))
        finally:
            other.close()

    def test_raw_csv_schema_and_text_control_fields_survive_loading(self):
        self.w._reset_plotter_logs()
        self.w.pressure_feedback_log_path = "control/reference.jsonl"
        rows = [self.w._record_plotter_sample(i*.01, 1, 0, 48000, 0, 0, False, 0, 0, 0, 0)
                for i in range(20)]
        self.w.plotter_spool.append(rows)
        path = Path(self.tmp.name) / "plotter.csv"
        self.w.plotter_spool.export(path, {"SessionID": "test"})
        frame, _ = load_raw(path)
        self.assertEqual(frame.PressureControlMode.tolist(), ["manual_voltage"]*20)
        self.assertEqual(frame.PressureControlLog.iloc[0], "control/reference.jsonl")
        self.assertEqual(frame.PressureSampleID.iloc[0], 0)

    def test_camera_adapter_uses_calibrated_pressure_not_voltage_order(self):
        cfg = PressureFeedbackSettings(1, 5, a_offset_kpa=10)
        self.w.pressure_feedback_worker = SimpleNamespace(
            controller=SimpleNamespace(settings=cfg), error=None, output_known=True)
        self.w.pressure_feedback_result = {"stable": True}
        self.w.pressure_raw_sample = (volts(95), volts(100), time.monotonic())
        self.w._camera_link = MagicMock()
        try:
            for t in (0, 1, 2, 10):
                self.w.pressure_commands.update(zip(gui.DAQ_CHANNELS.values(), (.99-t*.0001, 1.01+t*.0001)))
                self.w._camera_observe_sample(t)
            result = self.w._camera_history.resolve(5, .05, .25, True)
            self.assertEqual(result["direction"], "LEFT_TO_RIGHT")
            self.assertEqual(len(self.w._camera_history.changes), 1)
            self.w.pressure_raw_sample = (volts(95), volts(100), time.monotonic()-2)
            self.assertIsNone(self.w._pressure_feedback_direction())
        finally:
            self.w.pressure_feedback_worker = None
            self.w._camera_link = None

    def test_corrections_are_not_direction_switches(self):
        history = DirectionHistory()
        history.observe(0, 1, 1, semantic=True, flow=None)
        history.observe(2, .99, 1.01, semantic=True, flow="A_to_B")
        for i in range(30, 101):
            # Corrected pressure direction can oppose voltage ordering.
            history.observe(i/10, .99-i*.00001, 1.01+i*.00001,
                            semantic=True, flow="A_to_B")
        result = history.resolve(5, .05, .25, True)
        self.assertEqual(result["direction"], "LEFT_TO_RIGHT")
        self.assertEqual(result["direction_source"], "measured_feedback_sign")
        self.assertEqual(len(history.changes), 2)
        history.observe(11, 1, 1, semantic=True, flow=None)
        history.observe(12, 1, 1, semantic=True, flow=None)
        self.assertIsNone(history.resolve(11.5, .05, .25, True))

    def test_offline_review_ignores_pi_but_keeps_real_transitions(self):
        data = pd.DataFrame(dict(Time_s=[0, 1, 2, 3, 4, 5],
            PressureCommand_A_V=[1, 1.01, 1.02, 1.03, 1.04, 0],
            PressureCommand_B_V=[1, .99, .98, .97, .96, 0],
            PressureControlMode=["manual_voltage"] + ["differential_feedback"]*4 + ["manual_voltage"],
            PressureTargetDifferential_kPa=[float("nan"), 5, 5, 5, 10, float("nan")],
            SwitchEvent=[0, 1, 0, 0, 0, 1]))
        self.assertEqual(pressure_changes(data).Time_s.tolist(), [1, 4, 5])


if __name__ == "__main__":
    unittest.main()
