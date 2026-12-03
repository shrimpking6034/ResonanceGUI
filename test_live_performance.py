"""Data preservation and bounded GUI work for sustained acquisition."""
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import csv
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch, MagicMock
import numpy as np
from PyQt5.QtCore import QObject, pyqtSignal, QEvent, QCoreApplication
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QTableWidgetItem
import resonance_gui as base
import pyqtgraph as pg
from resonance_fpga_gui import FPGAMainWindow, FPGAPlotterWorker
from live_buffers import RollingBuffer
from test_resonance_fpga_gui import FakeFPGA


class ResultEmitter(QObject):
    completed=pyqtSignal(object)


class LivePerformanceTests(unittest.TestCase):
    def setUp(self):
        self.app=QApplication.instance() or QApplication([])
        self.temp=tempfile.TemporaryDirectory()
        self.patches=[patch.object(base,'STATE_DIR',Path(self.temp.name)),
            patch.object(FPGAMainWindow,'_connect_hardware',lambda w:None),
            patch.object(base,'nidaqmx',None)]
        for item in self.patches: item.start()
        self.w=FPGAMainWindow()
        self.w.language_manager.timer.stop()
        self.w.plotter_actual_rate_hz=1000.
        self.w._reset_plotter_logs()
        self.w.live_particle_thresholds=[dict(threshold_hz=.15)]

    def tearDown(self):
        self.w.fpga=None
        self.w.close()
        # Close linked graphics layouts before a later test triggers Python GC.
        for plot in self.w.findChildren((pg.PlotWidget,pg.GraphicsLayoutWidget)):
            plot.close()
        self.w.deleteLater()
        QCoreApplication.sendPostedEvents(None,QEvent.DeferredDelete)
        self.app.processEvents()
        for item in reversed(self.patches): item.stop()
        self.temp.cleanup()

    @staticmethod
    def batch(start,count):
        return [(i/1000.,1.,2.,39000.+i*.001,3.,4.,.0001) for i in range(start,start+count)]

    def test_rolling_recent_window_preserves_alignment_and_all_spooled_samples(self):
        w=self.w
        w.live_savgol_enabled.setChecked(False)
        w.live_residual_enabled.setChecked(False)
        w.plotter_window_spin.setValue(.5)
        with patch.object(base,'LIVE_LOG_MAX_ROWS',100), patch.object(base,'LIVE_LOG_WINDOW_S',1.), \
             patch.object(w,'_schedule_live_particle_analysis'), patch.object(w,'_refresh_plotter_ui'):
            for i in range(0,2000,50): w.on_plotter_batch(self.batch(i,50))
            self.assertEqual(w.received_sample_count,2000)
            self.assertEqual(w.plotter_spool.rows,2000)
            expected=np.arange(1000,2000,10)
            np.testing.assert_allclose(np.asarray(w.log_t),expected/1000.)
            np.testing.assert_allclose(np.asarray(w.log_f),39000.+expected*.001)
            self.assertTrue(all(len(getattr(w,name))==len(expected) for name in base.LIVE_LOG_FIELDS))
            self.assertIsInstance(w.log_t,RollingBuffer)
        np.testing.assert_allclose(np.asarray(w.analysis_t),np.arange(2000)/1000.)

    def test_batch_configuration_is_read_once_and_switch_events_not_lost(self):
        w=self.w
        with patch.object(w,'_schedule_live_particle_analysis'), patch.object(w,'_refresh_plotter_ui'), \
             patch.object(w.pll_setpoint_spin,'value',wraps=w.pll_setpoint_spin.value) as target, \
             patch.object(w,'_pressure_log_state',wraps=w._pressure_log_state) as pressure:
            w._switch_event_pending=True
            w.on_plotter_batch(self.batch(0,128))
            self.assertEqual(target.call_count,1)
            self.assertEqual(pressure.call_count,1)
            self.assertEqual(w.log_switch_event[0],1)
            self.assertIsNone(w._plotter_batch_context)

    def test_language_poll_skips_unchanged_tables_and_translates_only_changed_cells(self):
        w=self.w; manager=w.language_manager
        w.parameter_table.setRowCount(2000)
        w.parameter_table.setItem(0,0,QTableWidgetItem('kept'))
        w.parameter_table.setItem(1999,0,QTableWidgetItem('old'))
        manager.set_language('en')
        with patch.object(manager,'_widgets',side_effect=AssertionError('full traversal')), \
             patch.object(manager,'_item',wraps=manager._item) as item:
            manager._poll()
            self.assertEqual(item.call_count,0)
            w.parameter_table.item(1999,0).setText('전체 모드')
            w.live_event_list.addItem('전체 모드')
            w.parameter_amp.plot([1,2],[3,4],name='전체 모드')
            manager._poll()
            self.assertEqual(item.call_count,2)
        self.assertEqual(w.parameter_table.item(1999,0).text(),'All modes')
        self.assertEqual(w.live_event_list.item(w.live_event_list.count()-1).text(),'All modes')
        self.assertEqual(w.parameter_table.item(0,0).text(),'kept')
        self.assertEqual(w.parameter_amp.getPlotItem().legend.items[-1][1].text,'All modes')
        manager.set_language('ko')
        with patch.object(manager,'_widgets',side_effect=AssertionError('Korean scan')), \
             patch.object(manager,'_item',side_effect=AssertionError('Korean item scan')):
            manager._poll()

    def test_event_widget_is_bounded_but_archive_export_and_camera_are_complete(self):
        w=self.w
        w.analysis_t=RollingBuffer(np.arange(5000)/10.)
        w.analysis_f=RollingBuffer([39000.]*5000)
        w.plot_t=RollingBuffer([439.,440.])
        emitter=ResultEmitter(); emitter.generation=w.live_particle_generation
        emitter.completed.connect(w.on_live_particle_analysis)
        events=[dict(time_s=i*.4,family='short',depth_hz=.2,reference_ratio=10.) for i in range(1100)]
        with patch.object(w,'_send_camera_events') as send:
            emitter.completed.emit(dict(mode='detection',events=events,analyze_end=440.))
            self.assertEqual(len(w.live_particle_events),1100)
            self.assertEqual(w.live_event_list.count(),1000)
            self.assertEqual(len(send.call_args[0][0]),1100)
            # Overlapping snapshots must not publish the same events again.
            emitter.completed.emit(dict(mode='detection',events=events[-4:],analyze_end=440.))
            self.assertEqual(len(w.live_particle_events),1100)
            self.assertEqual(send.call_args[0][0],[])
        self.assertEqual(w._live_event_time_index(),[e['time_s'] for e in events])
        path=Path(self.temp.name)/'events.csv'
        with patch.object(base.QFileDialog,'getSaveFileName',return_value=(str(path),'')), \
             patch.object(base.QMessageBox,'information'):
            w.export_live_particle_csv()
        with path.open(encoding='utf-8-sig',newline='') as handle:
            self.assertEqual(len(list(csv.DictReader(handle))),1100)

    def test_mode7_live_worker_counts_complete_transits_once(self):
        w = self.w
        self.assertEqual(w.live_particle_profile_combo.currentData(), 'mode7')
        w.reset_live_particle_detector()
        t = np.arange(11000) / 1000.
        f = 40750. - 20. * np.tanh((t - 8.6) / .28)
        for start in (9.25, 9.68):
            for peak in start + .032 * np.arange(7):
                f -= .55 * np.exp(-.5 * ((t - peak) / .006) ** 2)
        with patch.object(base.LiveParticleAnalysisWorker, 'start', base.LiveParticleAnalysisWorker.run), \
             patch.object(w, '_refresh_plotter_ui'), patch.object(w, '_send_camera_events') as send:
            for left in range(0, len(t), 250):
                batch = [(x, 1., 2., y, 3., 4., .0001)
                         for x, y in zip(t[left:left+250], f[left:left+250])]
                w.on_plotter_batch(batch)
        self.assertEqual([e['peak_count'] for e in w.live_particle_events], [7, 7])
        np.testing.assert_allclose(w._live_event_time_index(), [9.346, 9.776], atol=.01)
        self.assertEqual(sum(len(call.args[0]) for call in send.call_args_list), 2)

    def test_pingpong_reverses_applied_pressures_on_confirmed_mode7_transits(self):
        w = self.w
        w.reset_live_particle_detector()
        t = np.arange(12500) / 1000.
        f = 40750. - 20. * np.tanh((t - 8.6) / .28)
        for start in (9.25, 10.0, 10.85):
            for peak in start + .032 * np.arange(7):
                f -= .55 * np.exp(-.5 * ((t - peak) / .006) ** 2)
        driver = MagicMock()
        write = driver.Task.return_value.__enter__.return_value.write
        worker = MagicMock(latest_sample_s=None)
        with patch.object(base, 'nidaqmx', driver), patch.object(w, 'plotter_worker', worker), \
             patch.object(base.LiveParticleAnalysisWorker, 'start', base.LiveParticleAnalysisWorker.run), \
             patch.object(w, '_refresh_plotter_ui'):
            w.pll_enable_btn.blockSignals(True)
            w.pll_enable_btn.setChecked(True)
            w.pll_enable_btn.blockSignals(False)
            w.pp_start_btn.click()
            write.assert_not_called()
            self.assertTrue(w.pingpong_active)
            for left in range(0, len(t), 250):
                if left == 8500:
                    w.pp_base_v_spin.setValue(.3)
                    w.pp_delta_v_spin.setValue(.02)
                    w.pressure_direction_combo.setCurrentIndex(1)
                    w.pressure_apply_btn.click()
                    # Edits waiting to be applied must not be used for the automatic swap.
                    w.pp_base_v_spin.setValue(.5)
                    w.pressure_direction_combo.setCurrentIndex(0)
                batch = [(x, 1., 2., y, 3., 4., .0001)
                         for x, y in zip(t[left:left+250], f[left:left+250])]
                w.on_plotter_batch(batch)
            np.testing.assert_allclose([call.args[0] for call in write.call_args_list],
                                       [[.29, .31], [.31, .29], [.29, .31]])
            self.assertEqual(len(w.live_particle_events), 3)
            self.assertEqual(w.pingpong_cycle_count, 2)
            self.assertEqual(len(w.pingpong_events), 2)
            self.assertTrue(w.pp_event_list.item(0).text().startswith("#1  →"))
            self.assertTrue(w.pp_event_list.item(1).text().startswith("#2  ←"))
            self.assertEqual(w._pressure_log_state()[2], 'B_to_A')
            w.pp_stop_btn.click()
            self.assertEqual(write.call_args.args[0], [0., 0.])

    def test_pingpong_skips_queued_events_from_before_arming_or_manual_pressure_change(self):
        w = self.w
        worker = MagicMock(latest_sample_s=9.)
        driver = MagicMock()
        write = driver.Task.return_value.__enter__.return_value.write
        emitter = ResultEmitter()
        emitter.generation = w.live_particle_generation
        emitter.completed.connect(w.on_live_particle_analysis)
        w.analysis_t = np.arange(0., 14., .01)
        w.analysis_f = np.full(len(w.analysis_t), 40750.)
        w._last_raw_t = 8.9

        def event(start):
            return dict(family='mode7', event_start_s=start, time_s=start+.1, event_end_s=start+.2,
                        duration_s=.2, depth_hz=.5, reference_ratio=10.)

        with patch.object(base, 'nidaqmx', driver), patch.object(w, 'plotter_worker', worker):
            w._write_pressure_pair(.29, .31)
            w.pll_enable_btn.blockSignals(True)
            w.pll_enable_btn.setChecked(True)
            w.pll_enable_btn.blockSignals(False)
            w.pp_start_btn.click()
            emitter.completed.emit(dict(mode='detection', events=[event(8.95)], analyze_end=9.5))
            self.assertEqual(write.call_count, 1)
            worker.latest_sample_s = 10.
            w._write_pressure_pair(.42, .38)
            emitter.completed.emit(dict(mode='detection', events=[event(9.9)], analyze_end=10.5))
            self.assertEqual(write.call_count, 2)
            worker.latest_sample_s = 12.
            w._last_raw_t = 12.
            payload = dict(mode='detection', events=[event(10.3), event(11.2)], analyze_end=12.)
            emitter.completed.emit(payload)
            emitter.completed.emit(payload)
            self.assertEqual(write.call_count, 3)
            self.assertEqual(write.call_args.args[0], [.38, .42])
            self.assertEqual(w.pingpong_cycle_count, 1)
            w.stop_plotter()
            self.assertFalse(w.pingpong_active)

    def test_pingpong_delay_uses_selected_mode_and_cancels_on_manual_change_or_stop(self):
        w = self.w
        w.live_particle_profile_combo.setCurrentIndex(w.live_particle_profile_combo.findData('mode10'))
        w.pp_reversal_delay_spin.setValue(.1)
        w._last_raw_t = 8.
        driver = MagicMock()
        write = driver.Task.return_value.__enter__.return_value.write
        worker = MagicMock(latest_sample_s=None)
        event = dict(family='mode10', event_start_s=9., event_end_s=9.8, time_s=9.4,
                     depth_hz=.5, duration_s=.8, frequency_hz=40749.5)
        with patch.object(base, 'nidaqmx', driver), patch.object(w, 'plotter_worker', worker):
            w.pll_enable_btn.blockSignals(True)
            w.pll_enable_btn.setChecked(True)
            w.pll_enable_btn.blockSignals(False)
            w.start_pingpong()
            w._write_pressure_pair(.31, .29)
            w._last_raw_t = 10.
            w._handle_pingpong_events([dict(event, family='mode7')])
            self.assertFalse(w._pingpong_reversal_timer.isActive())
            w._handle_pingpong_events([event])
            self.assertTrue(w._pingpong_reversal_timer.isActive())
            self.assertEqual(write.call_count, 1)
            QTest.qWait(180)
            self.assertEqual(write.call_count, 2)
            self.assertEqual(write.call_args.args[0], [.29, .31])

            later = dict(event, event_start_s=12., event_end_s=12.8, time_s=12.4)
            w._last_raw_t = 13.
            w._handle_pingpong_events([later])
            self.assertTrue(w._pingpong_reversal_timer.isActive())
            w._write_pressure_pair(.4, .3)
            QTest.qWait(180)
            self.assertEqual(write.call_count, 3)

            w._handle_pingpong_events([dict(later, event_start_s=14., event_end_s=14.8, time_s=14.4)])
            self.assertTrue(w._pingpong_reversal_timer.isActive())
            w.stop_pingpong()
            QTest.qWait(180)
            self.assertEqual(write.call_count, 4)
            self.assertEqual(write.call_args.args[0], [0., 0.])

    def test_pingpong_balance_changes_output_only_after_paired_transits(self):
        w = self.w
        w.pp_balance_check.setChecked(True)
        driver = MagicMock()
        write = driver.Task.return_value.__enter__.return_value.write
        worker = MagicMock(latest_sample_s=None)
        with patch.object(base, 'nidaqmx', driver), patch.object(w, 'plotter_worker', worker):
            w.pll_enable_btn.blockSignals(True)
            w.pll_enable_btn.setChecked(True)
            w.pll_enable_btn.blockSignals(False)
            w._write_pressure_pair(.11, .09)
            w.start_pingpong()
            self.assertEqual(write.call_count, 1)
            for index in range(6):
                start = 10. + 3 * index
                duration = .715 if index % 2 == 0 else .420
                event = dict(family='mode7', event_start_s=start, event_end_s=start + duration,
                             time_s=start + duration / 2, depth_hz=.5, duration_s=duration,
                             frequency_hz=40749.5)
                w._last_raw_t = start + 1.
                w._handle_pingpong_events([event])
                a, b = write.call_args.args[0]
                self.assertAlmostEqual((a + b) / 2, .1)
                if index < 5:
                    self.assertAlmostEqual(abs(a - b), .02)
            self.assertGreater(a - b, .02)
            self.assertEqual(w.pingpong_events[-1][4], 'B_to_A')
            self.assertIn('0.715', w.pp_balance_status.text())
            learned = w._saved_pingpong_bias_v
            self.assertGreater(learned, 0.)
            w._saved_pingpong_bias_v = None
            w._restore_last_settings()
            self.assertEqual(w._saved_pingpong_bias_v, learned)
            w._write_pressure_pair(.112, .088)
            self.assertIsNone(w._pingpong_balance)
            w.stop_pingpong()

    def test_pingpong_keeps_correcting_directional_delays_as_detection_intervals_drift(self):
        w = self.w
        w.pp_directional_delay_check.setChecked(True)
        w.pp_reversal_delay_spin.setValue(2.)
        w.pp_reverse_delay_spin.setValue(1.)
        w.pp_delay_balance_check.setChecked(True)
        w.pp_delay_limit_spin.setValue(1.)
        w.pp_balance_check.setChecked(True)
        w.pp_max_cycles_spin.setValue(0)
        driver = MagicMock()
        with patch.object(base, 'nidaqmx', driver), \
             patch.object(w, 'plotter_worker', MagicMock(latest_sample_s=None)):
            w.pll_enable_btn.blockSignals(True)
            w.pll_enable_btn.setChecked(True)
            w.pll_enable_btn.blockSignals(False)
            w._write_pressure_pair(.11, .09)
            w.start_pingpong()
            time_s = 10.
            expected_interval = None
            for i in range(169):
                forward = i % 2 == 0
                w._last_raw_t = time_s + .5
                w._handle_pingpong_events([dict(
                    family='mode7', event_start_s=time_s - .1, event_end_s=time_s + .1,
                    time_s=time_s, depth_hz=.5, duration_s=.2, frequency_hz=40749.5)])
                self.assertTrue(w._pingpong_reversal_timer.isActive())
                delay_s = w._pingpong_reversal_timer.interval() / 1000.
                if i < 2:
                    self.assertEqual(delay_s, 2. if forward else 1.)
                w._reverse_pingpong_pressure()
                interval_s, wait_s = w.pingpong_events[-1][-2:]
                self.assertAlmostEqual(interval_s, expected_interval)
                self.assertAlmostEqual(wait_s, delay_s, delta=.0005)
                if i == 72:
                    self.assertLess(w._pingpong_delay_balance.correction_s, -.5)
                    self.assertAlmostEqual(*w._pingpong_delay_balance.comparison, delta=.25)
                # Reverse the asymmetry halfway through a simulated run.
                transport_s = 5. + (1. if forward and i < 72 else 0.)
                if not forward and i >= 72:
                    transport_s += 2.
                expected_interval = transport_s + delay_s
                time_s += expected_interval

            self.assertGreater(w._pingpong_delay_balance.correction_s, .25)
            self.assertAlmostEqual(*w._pingpong_delay_balance.comparison, delta=.25)
            self.assertTrue(w.pingpong_active)
            self.assertIn("Δt=", w.pp_event_list.item(168).text())
            self.assertIn("반전 대기=", w.pp_event_list.item(168).text())

            exported = Path(self.temp.name) / "events.csv"
            with patch.object(base.QFileDialog, 'getSaveFileName', return_value=(str(exported), "")), \
                 patch.object(base.QMessageBox, 'information'):
                w.export_pingpong_csv()
            with exported.open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 169)
            self.assertEqual(rows[0]["DetectionInterval_s"], "")
            self.assertEqual(float(rows[0]["ReversalDelay_s"]), 2.)
            self.assertAlmostEqual(float(rows[-1]["DetectionInterval_s"]), interval_s)

            w._write_pressure_pair(.13, .09)
            self.assertEqual(w._pingpong_delay_balance.correction_s, 0.)
            self.assertIsNone(w._pingpong_delay_balance.comparison)
            self.assertEqual(w._pingpong_delay_s(True), 2.)
            self.assertEqual(w._pingpong_delay_s(False), 1.)
            w.stop_pingpong()

    def test_pingpong_resume_or_zero_applies_on_first_reversal_only(self):
        w = self.w
        w.pp_balance_check.setChecked(True)
        driver = MagicMock()
        write = driver.Task.return_value.__enter__.return_value.write
        worker = MagicMock(latest_sample_s=None)
        with patch.object(base, 'nidaqmx', driver), patch.object(w, 'plotter_worker', worker):
            w.pll_enable_btn.blockSignals(True)
            w.pll_enable_btn.setChecked(True)
            w.pll_enable_btn.blockSignals(False)
            w.pp_saved_bias_spin.setValue(-.004)
            w.pp_save_bias_btn.click()
            write.assert_not_called()
            w.pp_saved_bias_spin.setValue(.002)
            w._restore_last_settings()
            self.assertAlmostEqual(w.pp_saved_bias_spin.value(), -.004)
            w._write_pressure_pair(.11, .09)
            for index, (mode, expected) in enumerate((('resume', [.088, .112]), ('zero', [.11, .09]))):
                w.pp_balance_start_combo.setCurrentIndex(w.pp_balance_start_combo.findData(mode))
                previous = write.call_count
                w.start_pingpong()
                self.assertEqual(write.call_count, previous)
                self.assertFalse(w.pp_save_bias_btn.isEnabled())
                start = 10. + 5 * index
                w._last_raw_t = start + 1.
                w._handle_pingpong_events([dict(
                    family='mode7', event_start_s=start, event_end_s=start + .5,
                    time_s=start + .25, depth_hz=.5, duration_s=.5, frequency_hz=40749.5)])
                np.testing.assert_allclose(write.call_args.args[0], expected)
                self.assertIsNone(w._pingpong_balance._first)
                self.assertEqual(w._saved_pingpong_bias_v, -.004)
                # Plotter stop disarms while the last corrected output is still applied.
                w._disarm_pingpong()

    def test_pingpong_idle_timeout_waits_for_first_reversal_and_preserves_recording(self):
        w = self.w
        w.pp_idle_timeout_spin.setValue(.08)
        w.pp_settle_spin.setValue(0.)
        driver = MagicMock()
        write = driver.Task.return_value.__enter__.return_value.write
        worker = MagicMock(latest_sample_s=None)
        spool = w.plotter_spool
        with patch.object(base, 'nidaqmx', driver), patch.object(w, 'plotter_worker', worker):
            w.pll_enable_btn.blockSignals(True)
            w.pll_enable_btn.setChecked(True)
            w.pll_enable_btn.blockSignals(False)
            w._write_pressure_pair(.11, .09)
            w.start_pingpong()
            QTest.qWait(130)
            worker.stop.assert_not_called()
            self.assertEqual(write.call_count, 1)

            def transit(start):
                w._last_raw_t = start + .5
                return dict(family='mode7', event_start_s=start, event_end_s=start + .2,
                            time_s=start + .1, depth_hz=.5, duration_s=.2, frequency_hz=40749.5)

            w._handle_pingpong_events([transit(10.)])
            self.assertTrue(w._pingpong_idle_timer.isActive())
            w.pp_reversal_delay_spin.setValue(.35)
            w._handle_pingpong_events([transit(12.)])
            QTest.qWait(130)
            self.assertEqual(write.call_count, 2)
            worker.stop.assert_not_called()
            QTest.qWait(400)
            self.assertEqual([call.args[0] for call in write.call_args_list],
                             [[.11, .09], [.09, .11], [.11, .09], [0., 0.]])
            worker.stop.assert_called_once()
            self.assertFalse(w.pingpong_active)
            self.assertTrue(w.pll_enable_btn.isChecked())
            self.assertIs(w.plotter_spool, spool)
            self.assertEqual(w.measurement_metadata['PingPong_stop_reason'], 'particle_detection_timeout')
            self.assertTrue(w.measurement_metadata['PingPong_zero_output_succeeded'])

    def test_pingpong_timeout_stops_plotter_when_zero_command_fails(self):
        w = self.w
        w.pp_idle_timeout_spin.setValue(.1)
        w.start_pingpong()
        w.pingpong_cycle_count = 1
        driver = MagicMock()
        driver.Task.return_value.__enter__.return_value.write.side_effect = RuntimeError('fake DAQ failure')
        with patch.object(base, 'nidaqmx', driver), patch.object(w, 'stop_plotter') as stop_plotter:
            w._on_pingpong_idle_timeout()
        stop_plotter.assert_called_once()
        self.assertFalse(w.pingpong_active)
        self.assertFalse(w.measurement_metadata['PingPong_zero_output_succeeded'])

    def test_fpga_mailbox_limits_wakeups_without_losing_samples_on_stop(self):
        fpga=FakeFPGA(); fpga.running=True
        worker=FPGAPlotterWorker(fpga,12500.,coalesced=True)
        notifications=[]; errors=[]
        worker.batch_ready.connect(notifications.append)
        worker.failed.connect(errors.append)
        worker.start()
        try:
            QTest.qWait(850)
        finally:
            worker.stop(); self.assertTrue(worker.wait(2000))
        self.app.processEvents()
        samples=worker.take_pending_batch()
        self.assertFalse(errors,errors)
        self.assertGreater(len(samples),0)
        self.assertEqual(len(samples),worker._sample_index)
        self.assertEqual(len(notifications),1)
        np.testing.assert_allclose(np.diff([r[0] for r in samples]),1/12500.)


if __name__=='__main__': unittest.main()
