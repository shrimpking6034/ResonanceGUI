import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from PyQt5.QtWidgets import QApplication

from fpga_peak_verification import PEAK_CHECK_ORDER, interleaved_peak_report
from pll_validation import PLLValidationSettings
from test_fpga_pll_refinement import FastWorker, FakeController


def observations(*, gain=lambda t: 1., contrasts=None, times=None, noise=1.):
    contrasts = contrasts or dict(candidate=0., left=10000., right=15000.)
    times = times or list(range(9))
    return [dict(role=role, amplitude_counts=(1e6-contrasts[role])*gain(t),
                 amplitude_uncertainty_counts=noise, amplitude_host_monotonic_s=float(t))
            for role,t in zip(PEAK_CHECK_ORDER,times)]


class InterleavedReportTests(unittest.TestCase):
    def test_linear_common_drift_and_uneven_observation_times_preserve_contrasts(self):
        data=observations(gain=lambda t:1-.001*t, times=[0,.8,1.9,3.,4.5,5.,6.2,7.7,8.5])
        report=interleaved_peak_report(data,1.,.02)
        self.assertTrue(report["accepted"],report["failure_reasons"])
        for comparison in report["comparisons"]:
            expected=.01 if comparison["side"]=="left" else .015
            self.assertAlmostEqual(comparison["contrast_fraction"],expected)
        self.assertLess(report["reference_nonlinearity_counts"],1e-8)

    def test_flat_and_monotone_shapes_never_pass_because_of_drift(self):
        for contrasts in (dict(candidate=0.,left=0.,right=0.),
                          dict(candidate=0.,left=10000.,right=-10000.)):
            with self.subTest(contrasts=contrasts):
                report=interleaved_peak_report(observations(gain=lambda t:1-.001*t,
                    contrasts=contrasts),1.,.02)
                self.assertFalse(report["accepted"])
                self.assertIn("candidate_not_above_both_edges",report["failure_reasons"])

    def test_jumps_and_excessive_drift_remain_rejected(self):
        for gain,reason in ((lambda t:1. if t<4 else .98,"candidate_repeat_mismatch"),
                            (lambda t:1-.002*t,"reference_drift_exceeded")):
            with self.subTest(reason=reason):
                report=interleaved_peak_report(observations(gain=gain),1.,.01)
                self.assertFalse(report["accepted"])
                self.assertIn(reason,report["failure_reasons"])

    def test_nonlinearity_cannot_be_mistaken_for_a_resolved_peak(self):
        data=observations(gain=lambda t:1-.00005*t*t,
                          contrasts=dict(candidate=0.,left=100.,right=100.))
        report=interleaved_peak_report(data,1.,.02)
        self.assertFalse(report["accepted"])
        self.assertGreater(report["reference_nonlinearity_counts"],100.)
        self.assertTrue(all(c["required_contrast_counts"]>=2*report["reference_nonlinearity_counts"]
                            for c in report["comparisons"]))

    def test_disappearing_contrast_and_large_noise_are_not_averaged_into_success(self):
        data=observations()
        data[7]["amplitude_counts"]+=5000.
        report=interleaved_peak_report(data,1.,.02)
        self.assertFalse(report["accepted"])
        self.assertIn("contrast_repeat_mismatch",report["failure_reasons"])
        report=interleaved_peak_report(observations(noise=1e5),1.,.02)
        self.assertFalse(report["accepted"])
        self.assertIn("candidate_not_above_both_edges",report["failure_reasons"])

    def test_partial_invalid_or_unordered_observations_are_rejected(self):
        bad=observations()
        bad[3]["amplitude_host_monotonic_s"]=bad[2]["amplitude_host_monotonic_s"]
        nonfinite=observations()
        nonfinite[0]["amplitude_counts"]=float("nan")
        for data in (observations()[:-1],bad,nonfinite):
            with self.subTest(data=data), self.assertRaises(ValueError):
                interleaved_peak_report(data,1.,.02)


class MovingPeak(FastWorker):
    """A peak which shifts outside the first bracket after its discovery scan."""
    target=.02
    checking=False

    def _scan(self,p,width,record):
        super()._scan(p,width,record)
        self.checking=True

    def _samples(self,count=512):
        offset=self.controller.delay-.25
        if self.controller.signal=="frequency":
            return 39000+offset*3000,.01
        center=self.target if self.checking else .002
        return 1e6*(1-80*(offset-center)**2),1.


class InterleavedWorkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=QApplication.instance() or QApplication([])

    def run_worker(self,worker_class,**kwargs):
        controller=FakeController()
        with tempfile.TemporaryDirectory() as folder:
            worker=worker_class(controller,directory=folder,**kwargs)
            results=[];errors=[]
            worker.completed.connect(results.append)
            worker.failed.connect(errors.append)
            worker.run()
            log=json.loads(next(Path(folder).glob("*.json")).read_text(encoding="utf-8"))
            return controller, results, errors, log

    def test_slow_gain_drift_passes_fresh_comparisons_even_when_old_scan_would_disagree(self):
        class DriftingGain(FastWorker):
            def _samples(self,count=512):
                amplitude,uncertainty=super()._samples(count)
                if self.controller.signal!="frequency":
                    amplitude*=1-.0004*self.clock
                return amplitude,uncertainty
        controller,results,errors,log=self.run_worker(DriftingGain,
            validation_settings=replace(PLLValidationSettings(),projected_drift_limit_fraction=.02))
        self.assertEqual(errors,[])
        self.assertTrue(results[0]["verification_accepted"])
        check=log["attempts"][-1]["candidate_verification"]
        self.assertGreater(abs(check["scan_to_final_change_counts"])/check["scan_point"]["amplitude_counts"],.005)
        self.assertTrue(all(c["accepted"] for c in check["comparisons"]))
        self.assertAlmostEqual(controller.delay,.252,delta=.001)

    def test_boundary_in_verification_rescan_expands_until_new_peak_is_verified(self):
        controller,results,errors,log=self.run_worker(MovingPeak)
        self.assertEqual(errors,[])
        self.assertFalse(log["attempts"][0]["candidate_verification"]["accepted"])
        expanded=[r for r in log["attempts"] if r.get("range_expansion_reason")]
        self.assertEqual(len(expanded),2)
        self.assertTrue(all(r["selection_failure_reason"]=="boundary" for r in expanded))
        self.assertTrue(log["attempts"][-1]["candidate_verification"]["accepted"])
        self.assertAlmostEqual(controller.delay,.270,delta=.002)
        self.assertEqual(results[0]["search_half_width_turns"],1/32)
        self.assertTrue(controller.last_parameters.mode.enable_agc)

    def test_boundary_at_limit_does_not_expand_forever_or_accept_an_edge(self):
        class OutOfRange(MovingPeak):
            target=.04
        controller,results,errors,log=self.run_worker(OutOfRange)
        self.assertEqual(results,[])
        self.assertIn("재탐색 실패",errors[0])
        self.assertEqual(log["attempts"][-1]["selection_failure_reason"],"boundary")
        self.assertLessEqual(max(r["half_width_turns"] for r in log["attempts"]),1/32)
        self.assertLessEqual(len(log["attempts"]),4)
        self.assertAlmostEqual(controller.delay,.25)

    def test_cancellation_during_expanded_verification_rescan_restores_original_delay(self):
        class CancelExpansion(MovingPeak):
            def _scan(self,p,width,record):
                if record.get("verification_retry") and record["range_attempt"]==2:
                    self.stop()
                super()._scan(p,width,record)
        controller,results,errors,log=self.run_worker(CancelExpansion)
        self.assertEqual(results,[])
        self.assertIn("중지",errors[0])
        self.assertEqual(log["attempts"][-1]["rows"],[])
        self.assertTrue(controller.stopped)
        self.assertFalse(controller.last_parameters.mode.run)
        self.assertAlmostEqual(controller.delay,.25)

    def test_cancellation_retains_partial_cross_measurements_and_stops_output(self):
        class Cancelled(FastWorker):
            checked=0
            verifying=False
            def _scan(self,p,width,record):
                super()._scan(p,width,record)
                self.verifying=True
            def _point(self,p,offset):
                if self.verifying:
                    self.checked+=1
                    if self.checked==3:
                        self.stop()
                return super()._point(p,offset)
        controller,results,errors,log=self.run_worker(Cancelled)
        self.assertEqual(results,[])
        self.assertIn("중지",errors[0])
        check=log["attempts"][-1]["candidate_verification"]
        self.assertFalse(check["accepted"])
        self.assertEqual(len(check["measurements"]),2)
        self.assertTrue(controller.stopped)
        self.assertFalse(controller.last_parameters.mode.run)
        self.assertAlmostEqual(controller.delay,.25)

    def test_timeout_and_queue_loss_during_cross_check_never_authorize_a_candidate(self):
        class Interrupted(FastWorker):
            verifying=False
            loss=False
            def _scan(self,p,width,record):
                super()._scan(p,width,record)
                self.verifying=True
            def _point(self,p,offset):
                if self.verifying:
                    if self.loss:
                        self.controller.dropped_local_batches=1
                    else:
                        self.clock+=181.
                return super()._point(p,offset)
        class QueueLoss(Interrupted):
            loss=True
        for kind,expected in ((Interrupted,"제한 시간 초과"),(QueueLoss,"큐 누락")):
            with self.subTest(kind=kind):
                controller,results,errors,log=self.run_worker(kind)
                self.assertEqual(results,[])
                self.assertIn(expected,errors[0])
                self.assertFalse(log["attempts"][-1]["candidate_verification"]["accepted"])
                self.assertAlmostEqual(controller.delay,.25)
