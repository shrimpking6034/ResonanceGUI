"""Repeated split-peak validation with synthetic streams and the user's scan."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PyQt5.QtWidgets import QApplication

from fpga_pll_refinement import compare_peak_splits, select_amplitude_peak, PeakSelectionError
from test_fpga_pll_refinement import FastWorker, FakeController


SHALLOW=[900,920.25,940,960,980,995,1000,990,990,990,1000,995,980,960,940,920,900]
DEEP=[900,920.25,940,960,980,995,1000,980,950,980,1000,995,980,960,940,920,900]


def rows(amplitudes,noise=4.,width=1/128):
    return [dict(offset_turns=float(x),amplitude_counts=1000.*a,
                 amplitude_uncertainty_counts=1000.*noise)
            for x,a in zip(np.linspace(-width,width,17),amplitudes)]


def user_rows():
    # Final scan of fpga_delay_peak_20261026_192501_254143.json. This is one
    # historical observation, not evidence that another real scan agreed.
    amplitudes=[1140680.5,1141582.25,1141435.75,1142499.25,1141693.5,1141174.5,
                1141744.,1142501.5,1142777.25,1141974.5,1141960.25,1141698.75,
                1141426.25,1141461.5,1141160.5,1140651.75,1141162.5]
    noise=[533.5,529.,396.6,525.,274.75,267.5,264.75,389.92,272.5,531.5,
           396.22,266.,524.,520.,3.25,267.25,262.]
    return [dict(offset_turns=float(x),amplitude_counts=a,amplitude_uncertainty_counts=u)
            for x,a,u in zip(np.linspace(-.007812,.007812,17),amplitudes,noise)]


class FixtureWorker(FastWorker):
    profiles=None
    scan_index=0
    def _scan(self,p,width,record):
        self.scan_index=record['measurement_round']-1
        super()._scan(p,width,record)
    def _samples(self,count=512):
        self._check()
        offset=(self.controller.delay-.25+.5)%1-.5
        if self.controller.signal=='frequency': return 39000+3000*offset,.01
        profile=self.profiles[min(self.scan_index,len(self.profiles)-1)]
        i=int(np.clip(round(offset/(self.half_width/8))+8,0,16))
        return profile[i]['amplitude_counts'],profile[i]['amplitude_uncertainty_counts']


class SplitPeakTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.app=QApplication.instance() or QApplication([])

    def run_profiles(self,profiles,width=1/128,worker_type=FixtureWorker):
        c=FakeController()
        with tempfile.TemporaryDirectory() as folder:
            w=worker_type(c,half_width=width,directory=folder); w.profiles=profiles
            results=[];errors=[];progress=[]
            w.completed.connect(results.append);w.failed.connect(errors.append);w.progress.connect(progress.append)
            w.run()
            log=json.loads(next(Path(folder).glob('*.json')).read_text(encoding='utf-8'))
            return results,errors,log,c,progress

    def test_user_log_single_observation_requests_repeat_instead_of_accepting(self):
        profile=user_rows()
        with self.assertRaises(PeakSelectionError) as context:
            select_amplitude_peak(profile,.7912,.007812)
        self.assertEqual(context.exception.reason,'split')
        self.assertEqual(compare_peak_splits([dict(rows=profile)])['status'],'pending')

    def test_simulated_repeat_of_user_shape_merges_shallow_gap(self):
        profile=user_rows()
        evidence=compare_peak_splits([dict(rows=profile),dict(rows=profile)])
        self.assertEqual(evidence['status'],'mergeable')
        self.assertAlmostEqual(evidence['gaps'][0]['observations'][0]['valley_depth_counts'],1324.75)
        results,errors,log,c,_=self.run_profiles([profile,profile],width=.007812)
        self.assertEqual(errors,[])
        self.assertEqual(len(log['attempts']),2)
        self.assertEqual(results[0]['split_resolution']['status'],'mergeable')
        self.assertAlmostEqual(c.delay,.25)

    def test_noisy_plateau_merges_after_fresh_scan_and_keeps_original(self):
        results,errors,log,c,progress=self.run_profiles([rows(SHALLOW)])
        self.assertEqual(errors,[])
        self.assertEqual(results[0]['split_resolution']['status'],'mergeable')
        self.assertAlmostEqual(c.delay,.25)
        a,b=log['attempts']
        self.assertEqual(a['acquisition_order_offsets'],list(reversed(b['acquisition_order_offsets'])))
        self.assertTrue(any('골짜이 재측정' in p for p in progress))
        self.assertGreater(results[0]['selected_contrast_counts'],a['selection_details']['required_contrast_counts'])

    def test_true_double_peak_is_rejected_only_after_repeated_separation(self):
        results,errors,log,c,_=self.run_profiles([rows(DEEP,noise=1.)])
        self.assertFalse(results)
        self.assertIn('반복 측정에서도',errors[0])
        self.assertEqual(len(log['attempts']),2)
        self.assertEqual(log['attempts'][-1]['split_resolution']['status'],'separated')
        self.assertIn('valley depth=',errors[0])
        self.assertIn('observations=2',errors[0])
        self.assertAlmostEqual(c.delay,.25)
        self.assertTrue(c.last_parameters.mode.enable_agc)

    def test_inconsistent_gap_stops_as_unresolved_after_three_scans(self):
        borderline=SHALLOW.copy();borderline[7:10]=[985]*3
        results,errors,log,c,_=self.run_profiles([rows(SHALLOW),rows(borderline),rows(SHALLOW)])
        self.assertFalse(results)
        self.assertIn('잡음 때문에',errors[0])
        self.assertEqual(len(log['attempts']),3)
        self.assertEqual(log['attempts'][-1]['split_resolution']['status'],'uncertain')
        self.assertTrue(all(a['half_width_turns']==1/128 for a in log['attempts']))
        self.assertAlmostEqual(c.delay,.25)

    def test_repeat_can_resolve_single_region_without_merging(self):
        single=SHALLOW.copy();single[7:10]=[998]*3
        results,errors,log,_,_=self.run_profiles([rows(SHALLOW),rows(single)])
        self.assertEqual(errors,[])
        self.assertEqual(results[0]['split_resolution']['status'],'unique_after_repeat')
        self.assertEqual(len(log['attempts']),2)

    def test_original_delay_in_deep_valley_is_not_chosen_when_merging(self):
        shape=SHALLOW.copy();shape[5]=993;shape[6]=994;shape[8]=985
        profile=rows(shape)
        evidence=compare_peak_splits([dict(rows=profile),dict(rows=profile)])
        self.assertEqual(evidence['status'],'mergeable')
        # An original point below the near-maximum/edge requirements is never
        # made eligible just because it lies between two candidate regions.
        selected=select_amplitude_peak(profile,.25,1/128,merge_gaps=True)
        self.assertNotEqual(selected['delay_turns'],.25)
        self.assertGreater(selected['selected_contrast_counts'],12000.)

    def test_high_common_noise_cannot_make_flat_edges_acceptable(self):
        profile=rows([1000]*17,noise=100.)
        with self.assertRaises(PeakSelectionError) as context:
            select_amplitude_peak(profile,.25,1/128,merge_gaps=True)
        self.assertEqual(context.exception.reason,'noise')

    def test_drift_during_repeat_still_aborts_before_merging(self):
        class Drifts(FixtureWorker):
            def _point(self,p,offset):
                result=super()._point(p,offset)
                if self.scan_index==1:
                    self.repeat_points=getattr(self,'repeat_points',0)+1
                    if self.repeat_points>=self.points+2:
                        result['amplitude_counts']*=1.02
                return result
        results,errors,log,c,_=self.run_profiles([rows(SHALLOW)],worker_type=Drifts)
        self.assertFalse(results)
        self.assertIn('drift=',errors[0])
        self.assertAlmostEqual(c.delay,.25)

    def test_cancel_during_split_retry_restores_and_stops(self):
        class Cancels(FixtureWorker):
            def _scan(self,p,width,record):
                if record['measurement_round']==2:
                    self.cancelled=True
                super()._scan(p,width,record)
        results,errors,log,c,_=self.run_profiles([rows(SHALLOW)],worker_type=Cancels)
        self.assertFalse(results)
        self.assertIn('중지',errors[0])
        self.assertAlmostEqual(c.delay,.25)
        self.assertTrue(c.stopped)
        self.assertFalse(c.last_parameters.mode.run)

    def test_gui_displays_merged_reason_and_measured_evidence(self):
        import resonance_gui as gui
        from resonance_fpga_gui import FPGAMainWindow
        from test_resonance_fpga_gui import FakeFPGA
        results,errors,_,_,_=self.run_profiles([rows(SHALLOW)])
        self.assertEqual(errors,[])
        c=FakeFPGA()
        with tempfile.TemporaryDirectory() as folder, patch.object(gui,'STATE_DIR',Path(folder)), \
             patch.object(FPGAMainWindow,'_connect_hardware',lambda window:setattr(window,'fpga',c)):
            window=FPGAMainWindow()
            try:
                window.pll_enable_btn.blockSignals(True)
                window.pll_enable_btn.setChecked(False)
                window.pll_enable_btn.blockSignals(False)
                window._peak_outcome=(True,results[0]);window._peak_finished()
                self.assertIn('최대 후보 통합',window.fpga_peak_label.text())
                self.assertIn('valley depth=',window.fpga_peak_label.toolTip())
                window._abort_pll_start('판정 수치')
                self.assertTrue(window.pll_locked_label.wordWrap())
                self.assertEqual(window.pll_locked_label.toolTip(),'판정 수치')
            finally:
                window.close()
