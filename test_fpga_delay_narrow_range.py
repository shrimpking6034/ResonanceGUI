"""Audit narrow-delay behavior without changing instrument settings."""
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
from PyQt5.QtWidgets import QApplication

from fpga_pll_refinement import PeakSelectionError, select_amplitude_peak
from test_fpga_pll_refinement import FakeController, FastWorker


class ShapeWorker(FastWorker):
    peak_offset=0.
    noise=1.
    quantum=0.

    def _samples(self,count=512):
        self._check()
        p=self.controller.last_parameters
        offset=(self.controller.delay-p.pll_delay_turns+.5)%1-.5
        if self.controller.signal=='frequency':
            return p.frequency_hz+offset*3000,.01
        amplitude=1e6*(1-800*(offset-self.peak_offset)**2)
        if self.quantum:
            amplitude=round(amplitude/self.quantum)*self.quantum
        return amplitude,self.noise


class NarrowRangeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=QApplication.instance() or QApplication([])

    def run_case(self,half_width,peak_offset=0.,noise=1.,quantum=0.,center=.25):
        c=FakeController()
        c.last_parameters=replace(c.last_parameters,pll_delay_turns=center)
        c.delay=center
        with tempfile.TemporaryDirectory() as folder:
            w=ShapeWorker(c,half_width=half_width,directory=folder)
            w.peak_offset=peak_offset; w.noise=noise; w.quantum=quantum
            errors=[]; results=[]
            w.failed.connect(errors.append);w.completed.connect(results.append)
            w.run()
            log=json.loads(next(Path(folder).glob('*.json')).read_text(encoding='utf-8'))
            return errors,results,log,c

    def test_centered_resolved_peak_at_each_ui_width(self):
        for width in [1/128,1/256,1/512,1/1024,1/2048,.007813,.004,.002,.001,.000488]:
            with self.subTest(width=width):
                errors,results,log,c=self.run_case(width)
                self.assertEqual(errors,[])
                self.assertAlmostEqual(results[0]['delay_turns'],.25,places=6)
                self.assertEqual(len(log['attempts']),1)
                rows=log['attempts'][0]['rows']
                offsets=sorted(r['offset_turns'] for r in rows)
                self.assertEqual(len(offsets),17)
                np.testing.assert_allclose(np.diff(offsets),width/8)
                self.assertTrue(c.last_parameters.mode.enable_agc)

    def test_off_center_peak_inside_minimum_ui_range(self):
        width=1/2048
        for peak in [-.0002,.0002]:
            errors,results,_,_=self.run_case(width,peak_offset=peak)
            self.assertEqual(errors,[])
            self.assertAlmostEqual(results[0]['delay_turns'],.25+peak,delta=width/8)

    def test_narrow_search_wraps_at_zero_and_one(self):
        for center,peak in [(.0001,-.0002),(.9999,.0002)]:
            errors,results,_,_=self.run_case(1/2048,peak_offset=peak,center=center)
            self.assertEqual(errors,[])
            difference=(results[0]['delay_turns']-(center+peak)+.5)%1-.5
            self.assertLessEqual(abs(difference),(1/2048)/8)

    def test_edge_peak_expands_to_double_initial_width(self):
        width=1/2048
        errors,results,log,_=self.run_case(width,peak_offset=.0007)
        self.assertEqual(errors,[])
        self.assertEqual([a['half_width_turns'] for a in log['attempts']],[width,2*width])
        self.assertEqual(results[0]['search_half_width_turns'],2*width)

    def test_current_three_range_limit_stops_before_distant_peak(self):
        width=1/2048
        errors,results,log,c=self.run_case(width,peak_offset=.002)
        self.assertFalse(results)
        self.assertIn('탐색 경계',errors[0])
        self.assertEqual([a['half_width_turns'] for a in log['attempts']],[width,2*width,4*width])
        self.assertLess(4*width,.002)
        self.assertAlmostEqual(c.delay,.25)

    def test_reducing_range_can_hide_contrast_under_same_noise(self):
        errors,_,_,_=self.run_case(1/128,noise=100.)
        self.assertEqual(errors,[])
        errors,results,log,c=self.run_case(1/2048,noise=100.)
        self.assertFalse(results)
        self.assertIn('잡음/양자화',errors[0])
        self.assertEqual(len(log['attempts']),3)
        self.assertTrue(all(a['half_width_turns']==1/2048 for a in log['attempts']))
        self.assertAlmostEqual(c.delay,.25)

    def test_quantized_flat_narrow_peak_is_not_falsely_accepted(self):
        errors,results,log,_=self.run_case(1/2048,quantum=1000.)
        self.assertFalse(results)
        self.assertIn('잡음/양자화',errors[0])
        self.assertEqual(len(log['attempts']),3)

    def test_disconnected_top_candidates_request_repeat_measurement(self):
        amplitudes=[900,920,940,960,980,990,1000,990,990,990,1000,990,980,960,940,920,900]
        rows=[dict(offset_turns=float(x),amplitude_counts=float(a),amplitude_uncertainty_counts=1.)
              for x,a in zip(np.linspace(-1/2048,1/2048,17),amplitudes)]
        with self.assertRaises(ValueError) as context:
            select_amplitude_peak(rows,.25,1/2048)
        self.assertIsInstance(context.exception,PeakSelectionError)
        self.assertEqual(context.exception.reason,'split')
        self.assertEqual(len(context.exception.details['groups']),2)
        self.assertIn('여러 개',str(context.exception))
