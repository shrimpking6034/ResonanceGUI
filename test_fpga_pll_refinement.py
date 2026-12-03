import tempfile
import json
import os
os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
import time
import unittest
from pathlib import Path
from dataclasses import replace
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
from PyQt5.QtWidgets import QApplication
from fpga_registers import PLLUserParameters, ModeFields
from fpga_pll_refinement import (
    ClosedLoopDelayWorker, select_amplitude_peak, magnitude_repeatability, repeated_edge_rise)
from fpga_stream_health import DeliveryMonitor


class FakeController:
    channel=0
    receiver=None
    dropped_local_batches=0
    def __init__(self):
        self.last_parameters=PLLUserParameters(39000,38500,39500,50,55,
            cic_rate=32767,cic_bit_shift=21,pll_delay_turns=.25,
            mode=ModeFields(run=True,enable_agc=True,send_data_to_pc=True,run_nco_at_fixed_frequency=False))
        self.delay=.25
        self.mode=self.last_parameters.mode.encode()
        self.stopped=False
        self.signal="frequency"
    def stop_stream(self): pass
    def start_stream(self,signal="frequency"): self.signal=signal
    def drain_stream(self,*args): return []
    def write_named(self,name,value):
        if name=="delay": self.delay=value/(2**32-1)
        if name=="mode": self.mode=value
    def stop_output(self): self.stopped=True


class FastWorker(ClosedLoopDelayWorker):
    flat=False
    fail_after=None
    count=0
    clock=0.
    def _now(self): return self.clock
    def _wait(self,seconds):
        self._check()
        self.clock += seconds
    def _samples(self,count=512):
        self.count+=1
        if self.fail_after is not None and self.count>=self.fail_after:
            self.cancelled=True
            self._check()
        offset=self.controller.delay-.25
        if self.controller.signal=="frequency": return 39000+offset*3000, .01
        return (1e6 if self.flat else 1e6*(1-800*(offset-.002)**2)),1.


class RefinementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.app=QApplication.instance() or QApplication([])

    def test_peak_selected_and_tracking_agc_restored_without_restart(self):
        c=FakeController(); original=c.last_parameters
        with tempfile.TemporaryDirectory() as folder:
            worker=FastWorker(c,directory=folder)
            results=[]; failures=[]
            worker.completed.connect(results.append); worker.failed.connect(failures.append)
            worker.run()
            self.assertEqual(failures,[])
            self.assertAlmostEqual(c.delay,.252,delta=.0006)
            self.assertEqual(c.mode,original.mode.encode())
            self.assertTrue(c.last_parameters.mode.enable_agc)
            self.assertFalse(c.stopped)
            self.assertEqual(c.signal,"frequency")
            self.assertTrue(Path(results[0]["path"]).exists())

    def test_flat_and_cancel_restore_original_delay_and_agc(self):
        for flat,fail_after in ((True,None),(False,7)):
            c=FakeController()
            with tempfile.TemporaryDirectory() as folder:
                worker=FastWorker(c,directory=folder)
                worker.flat=flat; worker.fail_after=fail_after
                failures=[]; worker.failed.connect(failures.append)
                worker.run()
                self.assertTrue(failures)
                self.assertAlmostEqual(c.delay,.25)
                self.assertTrue(c.last_parameters.mode.enable_agc)
                self.assertEqual(c.mode,c.last_parameters.mode.encode())
                if fail_after is not None:
                    self.assertTrue(c.stopped)
                    self.assertFalse(c.last_parameters.mode.run)

    def test_edge_peak_is_rejected(self):
        rows=[dict(offset_turns=x,amplitude_counts=1000+i*100,amplitude_uncertainty_counts=1)
              for i,x in enumerate(np.linspace(-.01,.01,5))]
        with self.assertRaises(ValueError): select_amplitude_peak(rows,.25,.01)

    def test_recorded_narrow_scan_edge_rise_can_request_expansion_but_not_confirm_peak(self):
        # Edge, half-width and center points from the first two 18:59 scans.
        def scan(values, uncertainty):
            rows = [dict(offset_turns=x, amplitude_counts=float(a), amplitude_uncertainty_counts=u)
                    for x,a,u in zip((-.007812,-.003906,0.,.003906,.007812),values,uncertainty)]
            ref = rows[2]
            return dict(half_width_turns=.007812, rows=rows, selection_failure_reason="noise",
                        reference=ref, end_reference=dict(ref))
        first=scan([2234,2232.5,2232,2232,2234],[0.,.74,0.,0.,0.])
        repeat=scan([2234,2232,2232,2232.5,2233],[.5,0.,0.,.74,0.])
        with self.assertRaises(ValueError):
            select_amplitude_peak(first["rows"],.25,.007812)
        self.assertIn("left",repeated_edge_rise([first,repeat]))
        shifted=dict(repeat,end_reference=dict(repeat["reference"],amplitude_counts=2209.))
        self.assertEqual(repeated_edge_rise([first,shifted]),{})

    def test_repeatable_weak_edge_expands_then_still_checks_a_fresh_peak(self):
        class EdgeRise(FastWorker):
            def _scan(self,p,width,record):
                self.width = width
                super()._scan(p,width,record)

            def _point(self,p,offset):
                point=super()._point(p,offset)
                if getattr(self,"width",self.half_width) <= self.half_width:
                    amplitude=2232.+2.*(abs(offset)/self.half_width)**2
                    uncertainty=.75 if .4*self.half_width<abs(offset)<.6*self.half_width else .5
                else:
                    amplitude=2532.-3000000.*(offset-.010)**2
                    uncertainty=.5
                point.update(amplitude_counts=amplitude,amplitude_uncertainty_counts=uncertainty)
                return point
        with tempfile.TemporaryDirectory() as folder:
            c=FakeController(); worker=EdgeRise(c,directory=folder)
            results=[]; errors=[]
            worker.completed.connect(results.append); worker.failed.connect(errors.append)
            worker.run()
            self.assertEqual(errors,[])
            self.assertAlmostEqual(c.delay,.260,delta=.002)
            log=json.loads(Path(results[0]["path"]).read_text(encoding="utf-8"))
            first,repeat,wider=log["attempts"]
            self.assertEqual(first["selection_failure_reason"],"noise")
            self.assertTrue(repeat["edge_rise_expansion"])
            self.assertEqual(wider["half_width_turns"],2*repeat["half_width_turns"])
            self.assertTrue(wider["candidate_verification"]["accepted"])

    def test_initial_agc_transient_is_waited_out_before_scan(self):
        class Transient(FastWorker):
            def _samples(self,count=512):
                a,u=super()._samples(count)
                if self.controller.signal != "frequency":
                    a *= 1 + .04*max(0., 1-self.clock/8.)
                return a,u
        with tempfile.TemporaryDirectory() as folder:
            worker=Transient(FakeController(),directory=folder)
            results=[]; failures=[]
            worker.completed.connect(results.append); worker.failed.connect(failures.append)
            worker.run()
            self.assertEqual(failures,[])
            log=json.loads(Path(results[0]["path"]).read_text(encoding="utf-8"))
            ready=log["stabilizations"][0]
            self.assertTrue(ready["accepted"])
            self.assertGreaterEqual(ready["elapsed_s"],8.)
            self.assertLessEqual(abs(log["attempts"][0]["drift"]["change_fraction"]),.01)

    def test_persistent_drift_times_out_without_search_and_restores(self):
        class Drifting(FastWorker):
            def _samples(self,count=512):
                a,u=super()._samples(count)
                return (a*(1+.005*self.clock),u) if self.controller.signal != "frequency" else (a,u)
        with tempfile.TemporaryDirectory() as folder:
            c=FakeController(); worker=Drifting(c,directory=folder)
            failures=[]; worker.failed.connect(failures.append)
            worker.run()
            self.assertIn("시간 초과",failures[0])
            self.assertIn("projected drift=",failures[0])
            log=json.loads(next(Path(folder).glob("*.json")).read_text(encoding="utf-8"))
            self.assertFalse(log["stabilizations"][0]["accepted"])
            self.assertEqual(log["attempts"],[])
            self.assertAlmostEqual(c.delay,.25)
            self.assertTrue(c.last_parameters.mode.enable_agc)

    def test_scan_drift_remains_rejected_with_measured_details(self):
        class ScanDrift(FastWorker):
            scanning=False
            def _stabilize(self,p,report):
                super()._stabilize(p,report)
                self.scan_start=self.clock
                self.scanning=True
            def _samples(self,count=512):
                a,u=super()._samples(count)
                if self.scanning and self.controller.signal != "frequency":
                    a *= 1-.003*(self.clock-self.scan_start)
                return a,u
        with tempfile.TemporaryDirectory() as folder:
            worker=ScanDrift(FakeController(),directory=folder)
            failures=[]; worker.failed.connect(failures.append)
            worker.run()
            self.assertIn("drift=",failures[0])
            self.assertIn("limit=1.00%",failures[0])
            log=json.loads(next(Path(folder).glob("*.json")).read_text(encoding="utf-8"))
            self.assertTrue(log["stabilizations"][0]["accepted"])
            self.assertGreater(abs(log["attempts"][0]["drift"]["change_fraction"]),.01)

    def test_slow_trend_is_rejected_even_with_small_window_range(self):
        class SlowDrift(FastWorker):
            def _samples(self,count=512):
                a,u=super()._samples(count)
                return (a*(1+.0007*self.clock),u) if self.controller.signal != "frequency" else (a,u)
        with tempfile.TemporaryDirectory() as folder:
            worker=SlowDrift(FakeController(),directory=folder)
            failures=[]; worker.failed.connect(failures.append)
            worker.run()
            self.assertTrue(failures)
            log=json.loads(next(Path(folder).glob("*.json")).read_text(encoding="utf-8"))
            ready=log["stabilizations"][0]
            self.assertLess(ready["range_fraction"],.003)
            self.assertGreater(ready["projected_drift_fraction"],.01)

    def test_stable_but_unresolved_noise_is_not_reported_as_drift(self):
        class Noisy(FastWorker):
            def _samples(self,count=512):
                a,u=super()._samples(count)
                return a,1e6 if self.controller.signal != "frequency" else u
        with tempfile.TemporaryDirectory() as folder:
            worker=Noisy(FakeController(),directory=folder)
            failures=[]; worker.failed.connect(failures.append)
            worker.run()
            self.assertIn("잡음/양자화",failures[0])
            self.assertNotIn("시간 초과",failures[0])
            log=json.loads(next(Path(folder).glob("*.json")).read_text(encoding="utf-8"))
            self.assertEqual(len(log["attempts"]),3)
            self.assertTrue(all(s["accepted"] for s in log["stabilizations"]))
            self.assertEqual([r["amplitude_window_requested_s"] for r in log["attempts"]],[.05,.1,.2])
            self.assertTrue(all(r["half_width_turns"]==1/128 for r in log["attempts"]))

    def test_logged_stable_amplitudes_pass_despite_old_uncertainty_gate(self):
        # Last eight readings from the user's 2026-10-26 16:00:29 timeout.
        amplitudes=[915371,915370,914911,916806,915870,914687,916327.5,915374]
        uncertainties=[737.73,1480.57,814.21,1301.47,304.95,354.73,1707.61,809.28]
        class Replay(FastWorker):
            index=0
            def _point(self,p,offset): pass
            def _samples(self,count=512):
                i=min(self.index,len(amplitudes)-1); self.index+=1
                return amplitudes[i],uncertainties[i]
        worker=Replay(FakeController()); report={}
        worker._stabilize(worker.controller.last_parameters,report)
        self.assertTrue(report["accepted"])
        self.assertGreater(report["six_repeatability_fraction"],.003)
        self.assertLessEqual(report["range_fraction"],.003)

    def test_longer_acquisition_can_resolve_peak_without_widening(self):
        class Improves(FastWorker):
            def _samples(self,count=512):
                a,u=super()._samples(count)
                return a,(1e6 if self._amplitude_window_s==.05 else 1.) if self.controller.signal != "frequency" else u
        with tempfile.TemporaryDirectory() as folder:
            worker=Improves(FakeController(),directory=folder); results=[]; errors=[]
            worker.completed.connect(results.append); worker.failed.connect(errors.append)
            worker.run()
            self.assertEqual(errors,[])
            log=json.loads(Path(results[0]["path"]).read_text(encoding="utf-8"))
            self.assertEqual(len(log["attempts"]),2)
            self.assertAlmostEqual(results[0]["search_half_width_turns"],1/128)

    def test_magnitude_repeatability_does_not_assume_raw_sample_independence(self):
        centers=np.array([1000.,1010.,990.,1000.])
        a,u,_=magnitude_repeatability(np.repeat(centers,512),512)
        b,v,_=magnitude_repeatability(np.repeat(centers,2048),2048)
        self.assertEqual(a,b)
        self.assertEqual(u,v)
        self.assertGreaterEqual(u,10.)

    def test_actual_sampler_is_independent_of_udp_packet_framing(self):
        values=np.repeat([1000.,1010.,990.,1000.],512)
        results=[]
        for packet_size in [64,512,3000]:
            c=FakeController()
            padded=np.concatenate([values,np.full(1000,1e9)])
            batches=[SimpleNamespace(channel=0,values=padded[i:i+packet_size],
                missing_packets=0,sequence_classification="normal") for i in range(0,len(padded),packet_size)]
            c.drain_stream=lambda *args: batches
            worker=ClosedLoopDelayWorker(c); worker._selected_signal=2
            results.append(worker._samples())
            self.assertEqual(worker._last_amplitude_measurement["raw_sample_count"],2048)
        self.assertEqual(results,[results[0]]*3)

    def test_high_noise_cannot_relax_one_percent_scan_drift_limit(self):
        class Drift(FastWorker):
            def _point(self,p,offset):
                self.count+=1
                return dict(amplitude_counts=1e6 if self.count<=self.points+1 else 1.02e6,
                            amplitude_uncertainty_counts=1e5)
        worker=Drift(FakeController())
        record=dict(rows=[],range_attempt=1)
        with self.assertRaisesRegex(RuntimeError,"limit=1.00%"):
            worker._scan(worker.controller.last_parameters,1/128,record)

    def test_retries_increase_acquisition_even_at_low_stream_rate(self):
        c=FakeController()
        c.drain_stream=lambda *args: [SimpleNamespace(channel=0,values=np.ones(10000)*1000,
            missing_packets=0,sequence_classification="normal")]
        worker=ClosedLoopDelayWorker(c); worker._selected_signal=2
        counts=[]
        for duration in [.05,.1,.2]:
            worker._amplitude_window_s=duration
            worker._samples()
            counts.append(worker._last_amplitude_measurement["raw_sample_count"])
        self.assertEqual(counts,[2048,4096,8192])

    def test_global_search_deadline_remains_cancellable_and_restores(self):
        class Slow(FastWorker):
            def _stabilize(self,p,report):
                super()._stabilize(p,report)
                self.clock+=181
        with tempfile.TemporaryDirectory() as folder:
            c=FakeController(); worker=Slow(c,directory=folder); errors=[]
            worker.failed.connect(errors.append); worker.run()
            self.assertIn("제한 시간 초과",errors[0])
            self.assertAlmostEqual(c.delay,.25)
            self.assertTrue(c.last_parameters.mode.enable_agc)

    def test_high_noise_cannot_authorize_an_unresolved_interleaved_peak(self):
        class Changes(FastWorker):
            verifying=False
            direction=1
            def _stabilize(self,p,report):
                self.verifying=False
                super()._stabilize(p,report)
            def _scan(self,p,width,record):
                super()._scan(p,width,record)
                self.verifying=True
            def _point(self,p,offset):
                row=super()._point(p,offset)
                if self.verifying:
                    row["amplitude_counts"]*=1+self.direction*.02
                    row["amplitude_uncertainty_counts"]=1e5
                return row
        for direction in [-1,1]:
            with tempfile.TemporaryDirectory() as folder:
                c=FakeController(); worker=Changes(c,directory=folder); worker.direction=direction
                errors=[]; worker.failed.connect(errors.append); worker.run()
                self.assertIn("재측정 불일치",errors[0])
                log=json.loads(next(Path(folder).glob("*.json")).read_text(encoding="utf-8"))
                self.assertFalse(log["accepted"])
                self.assertEqual(len(log["attempts"]),2)
                for scan in log["attempts"]:
                    verification=scan["candidate_verification"]
                    self.assertFalse(verification["accepted"])
                    self.assertIn("candidate_not_above_both_edges",verification["failure_reasons"])
                self.assertAlmostEqual(c.delay,.25)

    def test_transient_peak_mismatch_gets_one_independent_rescan(self):
        class ChangesOnce(FastWorker):
            fail_next=False
            def _scan(self,p,width,record):
                super()._scan(p,width,record)
                self.fail_next=not record.get("verification_retry",False)
            def _point(self,p,offset):
                row=super()._point(p,offset)
                if self.fail_next:
                    self.fail_next=False
                    row["amplitude_counts"]*=.989
                return row
        with tempfile.TemporaryDirectory() as folder:
            c=FakeController(); worker=ChangesOnce(c,directory=folder)
            results=[]; errors=[]
            worker.completed.connect(results.append); worker.failed.connect(errors.append)
            worker.run()
            self.assertEqual(errors,[])
            self.assertAlmostEqual(c.delay,.252,delta=.0006)
            log=json.loads(Path(results[0]["path"]).read_text(encoding="utf-8"))
            first,retry=log["attempts"]
            self.assertFalse(first["candidate_verification"]["accepted"])
            self.assertTrue(retry["candidate_verification"]["accepted"])
            self.assertEqual(retry["half_width_turns"],first["half_width_turns"])
            self.assertEqual(retry["acquisition_order_offsets"],first["acquisition_order_offsets"][::-1])

    def test_quantized_interior_plateau_keeps_original_delay(self):
        # Regression: measured 2026-10-15 scan; 318/319-count magnitude steps.
        amplitudes=[404496,404814,405450,405450,405769,405769,406087,406087,406087,
                    406087,406087,406087,406087,406087,406087,405769,405450]
        rows=[dict(offset_turns=float(x),amplitude_counts=a,amplitude_uncertainty_counts=159.5 if i==16 else 0)
              for i,(x,a) in enumerate(zip(np.linspace(-.007813,.007813,17),amplitudes))]
        result=select_amplitude_peak(rows,.861731,.007813)
        self.assertAlmostEqual(result["delay_turns"],.861731)
        self.assertGreater(result["contrast_counts"],result["tolerance_counts"])
        self.assertLess(result["plateau_low_turns"],0)
        self.assertGreater(result["plateau_high_turns"],0)

    def test_boundary_plateau_expands_once_then_finds_peak(self):
        class Shifted(FastWorker):
            def _samples(self,count=512):
                offset=self.controller.delay-.25
                if self.controller.signal=="frequency":return 39000+offset*3000,.01
                return round(1e6*(1-800*(offset-.012)**2)/319)*319,1.
        c=FakeController()
        with tempfile.TemporaryDirectory() as folder:
            worker=Shifted(c,directory=folder)
            results=[];errors=[]
            worker.completed.connect(results.append);worker.failed.connect(errors.append)
            worker.run()
            self.assertEqual(errors,[])
            self.assertGreater(results[0]["search_half_width_turns"],1/128)
            self.assertAlmostEqual(results[0]["delay_turns"],.262,delta=.002)
            self.assertTrue(c.last_parameters.mode.enable_agc)

    def test_delivery_monitor_counts_verified_gaps(self):
        monitor=DeliveryMonitor()
        for i in range(10):
            monitor.observe(SimpleNamespace(host_monotonic_s=i*.1,values=np.zeros(128),missing_packets=1 if i==5 else 0))
        stats=monitor.summary(1280,2)
        self.assertAlmostEqual(stats["host_delivery_rate_hz"],1280)
        self.assertEqual(stats["missing_packets_verified"],1)
        self.assertTrue(stats["warnings"])

    def test_gui_starts_refinement_before_plotter_and_updates_delay(self):
        import resonance_gui as gui
        from resonance_fpga_gui import FPGAMainWindow
        from test_resonance_fpga_gui import FakeFPGA
        class Worker(FastWorker):
            def _samples(self,count=512):
                p=self.controller.last_parameters
                offset=(self.controller.delay_turns-p.pll_delay_turns+.5)%1-.5
                if self.controller.signal=="frequency": return p.frequency_hz+offset*3000,.01
                return 1e6*(1-800*(offset-.002)**2),1.
        c=FakeFPGA()
        with tempfile.TemporaryDirectory() as folder, patch.object(gui,"STATE_DIR",Path(folder)), \
             patch.object(FPGAMainWindow,"_connect_hardware",lambda window:setattr(window,"fpga",c)), \
             patch.object(FPGAMainWindow,"start_pll_preflight",lambda window:window._start_fpga_closed_loop() or True), \
             patch("fpga_refinement_gui.ClosedLoopDelayWorker",
                   lambda controller,**kwargs:Worker(controller,directory=Path(folder)/"diagnostics",**kwargs)):
            window=FPGAMainWindow()
            try:
                window.fpga_auto_delay_check.setChecked(False)
                window.fpga_peak_auto_check.setChecked(True)
                window.pll_center_spin.setValue(39000)
                window.pll_q_spin.setValue(50)
                window.fpga_pll_delay_spin.setValue(.25)
                window.pll_enable_btn.setChecked(True)
                self.assertIsNotNone(window.fpga_peak_worker)
                self.assertIsNone(window.plotter_worker)
                deadline=time.monotonic()+3
                while time.monotonic()<deadline and window.fpga_peak_worker is not None:
                    self.app.processEvents(); time.sleep(.01)
                self.app.processEvents()
                self.assertIsNotNone(window._last_peak_refinement)
                self.assertAlmostEqual(window.fpga_pll_delay_spin.value(),.252,delta=.0006)
                self.assertIsNotNone(window.plotter_worker)
                self.assertTrue(window.plotter_worker.isRunning())
            finally:
                window.close()
