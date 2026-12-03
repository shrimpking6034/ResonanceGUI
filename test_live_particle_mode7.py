"""Regression checks for live seven-peak transits on drifting PLL frequency."""

import unittest
import json
from pathlib import Path

import numpy as np

from live_particle_peaks import calibrate_peak_detector, detect_peak_trains, peak_trains_overlap
from particle_review_core import Settings


class Mode7DetectionTests(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(0, 23, .0005)
        # Pressure transitions shift the PLL by many times the particle amplitude.
        self.f = (40750 + .4 * self.t + 20 * np.tanh((self.t - 11.1) / .37)
                  - 24 * np.tanh((self.t - 19.5) / .20)
                  + np.random.default_rng(86).normal(0, .035, len(self.t)))

    def add_train(self, first_s, spacing_s, count=7):
        for index in range(count):
            center = first_s + spacing_s * index
            self.f -= .51 * np.exp(-.5 * ((self.t - center) / (.19 * spacing_s)) ** 2)

    def calibrate(self):
        blank = self.t < 8
        return calibrate_peak_detector(self.t[blank], self.f[blank], Settings())

    def test_detects_fast_and_slow_trains_amid_drift_and_rejects_other_peak_counts(self):
        self.add_train(9.6, .034)
        self.add_train(11.5, .034)
        self.add_train(12.2, .060, count=6)
        self.add_train(13.6, .060, count=8)
        self.add_train(15, .445)
        events = detect_peak_trains(self.t, self.f, Settings(), self.calibrate(), 7, after_s=8)
        self.assertEqual([event['peak_count'] for event in events], [7, 7, 7])
        np.testing.assert_allclose([event['time_s'] for event in events],
                                   [9.702, 11.602, 16.335], atol=.015)

    def test_confirmation_waits_for_following_samples(self):
        self.add_train(10, .070)
        thresholds = self.calibrate()
        events = detect_peak_trains(self.t, self.f, Settings(), thresholds, 7, after_s=8)
        self.assertEqual(len(events), 1)
        event, = events
        for cutoff, expected in ((event['event_end_s'] + .01, 0),
                                 (event['confirmed_at_s'] + .01, 1)):
            observed = self.t <= cutoff
            result = detect_peak_trains(self.t[observed], self.f[observed], Settings(),
                                        thresholds, 7, after_s=8)
            self.assertEqual(len(result), expected)
        settings = Settings(analyze_start=11., analyze_end=12.)
        self.assertEqual(detect_peak_trains(self.t, self.f, settings, thresholds, 7), [])

    def test_bounds_include_outer_flanks_without_moving_peak_or_confirmation_times(self):
        self.add_train(10, .070)
        event, = detect_peak_trains(self.t,self.f,Settings(),self.calibrate(),7,after_s=8)
        self.assertAlmostEqual(event['first_peak_time_s'],10,delta=.005)
        self.assertAlmostEqual(event['last_peak_time_s'],10.42,delta=.005)
        self.assertLess(event['event_start_s'],9.97)
        self.assertGreater(event['event_start_s'],9.935)
        self.assertGreater(event['event_end_s'],10.45)
        self.assertLess(event['event_end_s'],10.485)
        self.assertAlmostEqual(event['duration_s'],event['event_end_s']-event['event_start_s'])
        self.assertAlmostEqual(event['time_s'],10.21,delta=.005)
        self.assertGreater(event['confirmed_at_s'],event['event_end_s'])

    def test_duplicate_check_uses_peak_train_even_when_full_windows_overlap(self):
        first=dict(event_start_s=9.9,event_end_s=10.5,first_peak_time_s=10,last_peak_time_s=10.4)
        second=dict(event_start_s=10.45,event_end_s=11,first_peak_time_s=10.55,last_peak_time_s=10.95)
        self.assertFalse(peak_trains_overlap(first,second))
        self.assertTrue(peak_trains_overlap(first,dict(first,event_start_s=9.8)))

    def test_experimental_29s_transit_includes_onset_and_return(self):
        folder=Path(__file__).parent/'testdata'
        raw=np.genfromtxt(folder/'mode7_outer_flanks.csv',delimiter=',',names=True)
        reference=json.loads((folder/'mode7_outer_flanks.json').read_text(encoding='utf-8'))
        event,=detect_peak_trains(raw['Time_s'],raw['Frequency_Hz'],Settings(),
                                 reference['thresholds'],7,after_s=8)
        lo,hi=reference['expected_start_range_s']
        self.assertTrue(lo<=event['event_start_s']<=hi)
        lo,hi=reference['expected_end_range_s']
        self.assertTrue(lo<=event['event_end_s']<=hi)
        self.assertAlmostEqual(event['first_peak_time_s'],29.29500868,places=7)
        self.assertAlmostEqual(event['last_peak_time_s'],29.65151364,places=7)
        self.assertAlmostEqual(event['confirmed_at_s'],29.91203551,places=7)
        self.assertAlmostEqual(event['depth_hz'],.40828923039151666,places=8)

    def test_timestamp_gap_cannot_join_partial_trains(self):
        self.add_train(9.6, .034)
        self.add_train(15, .070)
        cutoff = 9.6 + 3.5 * .034
        valid = np.abs(self.t - cutoff) > .004
        events = detect_peak_trains(self.t[valid], self.f[valid], Settings(), self.calibrate(), 7, after_s=8)
        self.assertEqual(len(events), 1)
        self.assertAlmostEqual(events[0]['time_s'], 15.21, delta=.015)

    def test_each_mode_selects_only_matching_peak_count(self):
        for count in range(4, 11):
            self.add_train(9 + (count - 4) * 1.8, .072, count)
        thresholds = self.calibrate()
        for count in range(4, 11):
            with self.subTest(count=count):
                events = detect_peak_trains(self.t, self.f, Settings(), thresholds, count, after_s=8)
                self.assertEqual([event['peak_count'] for event in events], [count])
                self.assertAlmostEqual(events[0]['first_peak_time_s'], 9 + (count - 4) * 1.8, delta=.01)
                self.assertLess(events[0]['event_start_s'],events[0]['first_peak_time_s'])
                self.assertGreater(events[0]['event_end_s'],events[0]['last_peak_time_s'])


if __name__ == '__main__':
    unittest.main()
