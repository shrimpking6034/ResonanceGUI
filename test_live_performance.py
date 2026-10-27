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
