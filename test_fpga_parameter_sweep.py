import json
import os
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication, QMessageBox

from fpga_parameter_sweep import (ParameterSweepSettings, ParameterSweepWorker, build_runs,
                                  load_experiment, summarize, comparison_trace)
from fpga_registers import PLLUserParameters
from fpga_resonance_gui import SweepWorker
from test_fpga_auto_sweep import SyntheticController


class RecordingController(SyntheticController):
    def __init__(self, **kwargs):
        super().__init__(centers=(1000,), **kwargs)
        self.configurations = []
        self.sample_counts = []

    def apply_parameters(self, parameters):
        super().apply_parameters(parameters)
        self.configurations.append(parameters)

    def complex_response(self, f, count):
        self.sample_counts.append(count)
        return self.parameters.drive_amplitude_fraction * super().complex_response(f, count)


class ParameterSweepTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)/'experiment'
        self.params = PLLUserParameters(900, 900, 1100, 100, 30, drive_amplitude_fraction=.2)
        self.settings = ParameterSweepSettings(low_hz=960, high_hz=1040, step_hz=2,
            values=(.3, .5), samples=16, condition_settle_s=.07)

    def run_worker(self, settings=None, controller=None):
        worker = ParameterSweepWorker(controller or RecordingController(), self.params,
                                       settings or self.settings, self.directory)
        with patch.object(SweepWorker, '_pause', lambda *args: None):
            worker.run()
        return worker

    def test_invalid_conditions_fail_before_output(self):
        for changes in (dict(values=(.3,)), dict(values=(.3, .3)), dict(values=(.3, float('nan'))),
                        dict(values=(.3, 1.1)), dict(variable='samples', values=(16., 32.5)),
                        dict(variable='settle', values=(.01, .1)), dict(step_hz=.001),
                        dict(repeats=0), dict(high_hz=959)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                build_runs(replace(self.settings, **changes), self.params)

    def test_only_selected_factor_changes_and_order_is_blocked(self):
        for variable, values in [('drive', (.3, .5)), ('settle', (.05, .1)), ('samples', (16, 32))]:
            settings = replace(self.settings, variable=variable, values=values, repeats=3, randomize=True, seed=17)
            runs = build_runs(settings, self.params)
            self.assertEqual(runs, build_runs(settings, self.params))
            self.assertEqual([r['repeat'] for r in runs], [1, 1, 2, 2, 3, 3])
            for repeat in range(1, 4):
                self.assertEqual(set(r['value'] for r in runs if r['repeat'] == repeat), set(values))
            for row in runs:
                for key, expected in [('drive', .2), ('settle', .1), ('samples', 16)]:
                    self.assertEqual(row[key], row['value'] if key == variable else expected)

    def test_cartesian_conditions_are_complete_stable_and_repeat_by_block(self):
        from itertools import product
        settings = replace(self.settings, variable='all', drive_values=(.3, .5),
                           settle_values=(.05, .2), sample_values=(8, 32), repeats=2,
                           randomize=True, seed=7)
        runs = build_runs(settings, self.params)
        self.assertEqual(runs, build_runs(settings, self.params))
        self.assertEqual(len(runs), 16)
        expected = set(product(settings.drive_values, settings.settle_values, settings.sample_values))
        for repeat in (1, 2):
            block = [r for r in runs if r['repeat'] == repeat]
            self.assertEqual({(r['drive'], r['settle'], r['samples']) for r in block}, expected)
            self.assertEqual({r['value'] for r in block}, set(range(1, 9)))
        reference = next(r for r in runs if r['value'] == 1)
        self.assertEqual((reference['drive'], reference['settle'], reference['samples']), (.3, .05, 8))
        self.assertEqual([r['repeat'] for r in runs], [1]*8+[2]*8)

    def test_cartesian_validation_and_single_value_fixed_axis(self):
        settings = replace(self.settings, variable='all', drive_values=(.3,), settle_values=(.05, .1),
                           sample_values=(16,))
        self.assertEqual(len(build_runs(settings, self.params)), 2)
        for changes in (dict(drive_values=()), dict(drive_values=(.3, .3)),
                        dict(settle_values=(.01,)), dict(sample_values=(16.5,)),
                        dict(sample_values=(float('nan'),)),
                        dict(drive_values=tuple(np.linspace(0, 1, 20)),
                             settle_values=tuple(np.linspace(.05, 1, 20)), sample_values=tuple(range(1, 21)))):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                build_runs(replace(settings, **changes), self.params)

    def test_cartesian_measurement_save_and_statistics_do_not_pool_conditions(self):
        settings = replace(self.settings, variable='all', drive_values=(.3, .5),
                           settle_values=(.05, .1), sample_values=(8, 16), repeats=2,
                           randomize=True, seed=3)
        with patch('fpga_parameter_sweep.fit_complex_resonance', side_effect=ValueError('no fit')):
            worker = self.run_worker(settings)
        experiment, traces = load_experiment(self.directory)
        self.assertEqual(experiment['version'], 2)
        self.assertEqual(experiment['reference_value'], 1)
        self.assertEqual(worker.outcome['status'], 'complete', worker.outcome)
        self.assertEqual(len(traces), 16)
        stats = json.loads((self.directory/'statistics.json').read_text(encoding='utf-8'))
        self.assertEqual(len(stats), 8)
        self.assertTrue(all(r['completed'] == 2 for r in stats))
        for row, applied in zip(worker.runs, worker.controller.configurations):
            self.assertEqual(row['drive'], applied.drive_amplitude_fraction)
            self.assertEqual(row['samples'], row['min_samples'])
            np.testing.assert_array_equal(traces[row['id']]['requested_freqs'], worker.frequencies)
        self.assertEqual(len({(r['drive'], r['settle'], r['samples']) for r in stats}), 8)

    def test_gui_cartesian_configuration_and_separate_trend_series(self):
        import resonance_gui as base
        from resonance_fpga_gui import FPGAMainWindow
        with patch.object(base, 'STATE_DIR', Path(self.temp.name)/'state'), \
             patch.object(FPGAMainWindow, '_connect_hardware', lambda w: None):
            window = FPGAMainWindow()
            try:
                window.fpga = RecordingController()
                window.parameter_variable.setCurrentIndex(window.parameter_variable.findData('all'))
                for key, text in [('drive', '.3, .5'), ('settle', '.05, .1'), ('samples', '8,16')]:
                    window.parameter_axis_values[key].setText(text)
                window.parameter_low.setValue(960)
                window.parameter_high.setValue(1040)
                window.parameter_step.setValue(2)
                with patch.object(SweepWorker, '_pause', lambda *args: None), \
                     patch('fpga_parameter_sweep.fit_complex_resonance', side_effect=ValueError('no fit')), \
                     patch.object(QMessageBox, 'warning', side_effect=AssertionError('unexpected GUI error')):
                    window.preview_parameter_sweep()
                    self.assertEqual(window.parameter_table.rowCount(), 8)
                    self.assertFalse(window.parameter_values.isEnabled())
                    window.start_parameter_sweep(directory=self.directory)
                    self.assertTrue(window.parameter_worker.wait(15000))
                    self.app.processEvents()
                    self.assertEqual(window.parameter_summary.rowCount(), 8)
                    window.parameter_metric.setCurrentIndex(window.parameter_metric.findData('max_amplitude'))
                    for key in ('drive', 'settle', 'samples'):
                        window.parameter_trend_axis.setCurrentIndex(window.parameter_trend_axis.findData(key))
                        self.assertEqual(len(window.parameter_trend.listDataItems()), 8)
                        self.assertTrue(all(len(curve.xData) == 2 for curve in window.parameter_trend.listDataItems()))
                    window.parameter_display.setCurrentIndex(window.parameter_display.findData('relative'))
                    self.assertEqual(len(window.parameter_amp.listDataItems()), 8)
                    window.open_parameter_experiment(directory=self.directory)
                    self.assertEqual(window.parameter_summary.rowCount(), 8)
                    for key, value in [('settle', .05), ('samples', 8)]:
                        combo = window.parameter_filters[key]
                        combo.setCurrentIndex(combo.findData(value))
                    self.assertEqual(len(window.parameter_amp.listDataItems()), 2)
                    self.assertEqual(window.parameter_summary.rowCount(), 2)
                    window.parameter_trend_axis.setCurrentIndex(window.parameter_trend_axis.findData('drive'))
                    self.assertEqual(len(window.parameter_trend.listDataItems()), 2)
            finally:
                window.fpga = None
                window.close()

    def test_drive_series_shared_grid_settings_and_reload(self):
        worker = self.run_worker(replace(self.settings, repeats=2))
        self.assertEqual(worker.outcome['status'], 'complete', worker.outcome)
        experiment, traces = load_experiment(self.directory)
        self.assertEqual(len(traces), 4)
        baseline = None
        for row in worker.runs:
            data = traces[row['id']]
            requested = data['requested_freqs']
            if baseline is None:
                baseline = requested
            np.testing.assert_array_equal(requested, baseline)
            self.assertEqual(row['status'], 'complete', row)
            self.assertTrue(row['fit_accepted'], row)
            self.assertAlmostEqual(row['f0_hz'], 1000, delta=1)
            folder = self.directory/row['folder']
            saved = json.loads((folder/'settings.json').read_text(encoding='utf-8'))
            self.assertEqual(saved['parameters']['drive_amplitude_fraction'], row['value'])
            self.assertTrue((folder/'applied_settings.json').exists())
        applied = worker.controller.configurations
        self.assertEqual([p.drive_amplitude_fraction for p in applied], [.3, .5, .3, .5])
        self.assertEqual(len({p.cic_rate for p in applied}), 1)
        self.assertEqual(experiment['reference_value'], .3)
        # Original single-variable experiments had no Cartesian axis settings.
        experiment['version'] = 1
        for key in ('drive_values', 'settle_values', 'sample_values'):
            experiment['settings'].pop(key)
        (self.directory/'experiment.json').write_text(json.dumps(experiment), encoding='utf-8')
        old, old_traces = load_experiment(self.directory)
        self.assertEqual(old['version'], 1)
        self.assertEqual(len(old_traces), 4)
        self.assertTrue((self.directory/'statistics.csv').exists())
        self.assertFalse(worker.controller.running)

    def test_settle_and_samples_reach_measurement_and_wait_after_apply(self):
        for variable, values in [('settle', (.05, .2)), ('samples', (8, 32))]:
            with self.subTest(variable=variable):
                directory = self.directory/variable
                settings = replace(self.settings, variable=variable, values=values)
                controller = RecordingController()
                worker = ParameterSweepWorker(controller, self.params, settings, directory)
                pauses = []
                def pause(segment, seconds):
                    pauses.append((seconds, controller.running, len(controller.configurations)))
                with patch.object(SweepWorker, '_pause', pause):
                    worker.run()
                self.assertEqual(worker.outcome['status'], 'complete', worker.outcome)
                n = len(worker.frequencies)
                if variable == 'samples':
                    self.assertEqual(controller.sample_counts, [8]*n + [32]*n)
                else:
                    self.assertEqual([p[0] for p in pauses if p[0] != .07], [.05]*n + [.2]*n)
                waits = [p for p in pauses if p[0] == .07]
                self.assertEqual(waits, [(.07, True, 1), (.07, True, 2)])

    def test_stop_preserves_partial_and_pending_and_stops_output(self):
        worker = ParameterSweepWorker(RecordingController(), self.params, self.settings, self.directory)
        worker.point.connect(lambda p: worker.stop() if p['count'] == 3 else None, Qt.DirectConnection)
        with patch.object(SweepWorker, '_pause', lambda *args: None):
            worker.run()
        experiment, traces = load_experiment(self.directory)
        self.assertEqual(experiment['status'], 'stopped')
        self.assertEqual([r['status'] for r in experiment['runs']], ['stopped', 'pending'])
        self.assertEqual(len(traces[1]['freqs']), 3)
        self.assertFalse(worker.controller.running)

    def test_communication_failure_preserves_partial_and_aborts(self):
        worker = self.run_worker(controller=RecordingController(fail_after=3))
        experiment, traces = load_experiment(self.directory)
        self.assertEqual(worker.outcome['status'], 'failed')
        self.assertIn('TCP failure', worker.outcome['error'])
        self.assertEqual([r['status'] for r in experiment['runs']], ['failed', 'pending'])
        self.assertEqual(len(traces[1]['freqs']), 3)
        self.assertFalse(worker.controller.running)

    def test_fit_failure_continues_to_next_condition(self):
        with patch('fpga_parameter_sweep.fit_complex_resonance', side_effect=ValueError('no fit')):
            worker = self.run_worker()
        self.assertEqual(worker.outcome['status'], 'complete')
        self.assertTrue(all(r['status'] == 'complete' and not r['fit_accepted'] for r in worker.runs))
        self.assertTrue(all('no fit' in r['fit_notes'] for r in worker.runs))

    def test_stop_during_fit_does_not_start_next_condition(self):
        worker = ParameterSweepWorker(RecordingController(), self.params, self.settings, self.directory)
        def cancelled(*args, **kwargs):
            worker.stop()
            raise InterruptedError('cancelled fit')
        with patch.object(SweepWorker, '_pause', lambda *args: None), \
             patch('fpga_parameter_sweep.fit_complex_resonance', side_effect=cancelled):
            worker.run()
        experiment, traces = load_experiment(self.directory)
        self.assertEqual(experiment['status'], 'stopped')
        self.assertEqual([r['status'] for r in experiment['runs']], ['stopped', 'pending'])
        self.assertEqual(len(traces[1]['freqs']), len(worker.frequencies))
        self.assertFalse(worker.controller.running)

    def test_fit_storage_error_aborts_instead_of_becoming_fit_rejection(self):
        from fpga_parameter_sweep import write_json
        def failing_save(path, data):
            if Path(path).name == 'fit.json':
                raise OSError('disk full')
            return write_json(path, data)
        with patch('fpga_parameter_sweep.write_json', side_effect=failing_save):
            worker = self.run_worker()
        self.assertEqual(worker.outcome['status'], 'failed')
        self.assertIn('disk full', worker.outcome['error'])
        self.assertEqual([r['status'] for r in worker.runs], ['failed', 'pending'])
        self.assertFalse(worker.controller.running)

    def test_statistics_exclude_failed_and_rejected_fits(self):
        rows = [dict(value=.3, status='complete', f0_hz=1000, q=100, max_amplitude=10,
                     elapsed_s=1, mean_sem=.1, fit_accepted=True),
                dict(value=.3, status='complete', f0_hz=9999, q=9999, max_amplitude=14,
                     elapsed_s=3, mean_sem=.2, fit_accepted=False),
                dict(value=.5, status='complete', f0_hz=1002, q=110, max_amplitude=20,
                     elapsed_s=2, mean_sem=.1, fit_accepted=True),
                dict(value=.5, status='failed', f0_hz=2000, q=200, fit_accepted=True)]
        stats = summarize(rows, (.3, .5))
        self.assertEqual(stats[0]['f0_hz'], 1000)
        self.assertEqual(stats[0]['max_amplitude'], 12)
        self.assertAlmostEqual(stats[0]['max_amplitude_std'], np.sqrt(8))
        self.assertEqual(stats[1]['delta_f0_hz'], 2)
        self.assertEqual(stats[1]['completed'], 1)

    def test_relative_phase_wrap_reference_mean_and_zero_drive(self):
        def trace(f, amp, phase):
            z = amp*np.exp(1j*np.deg2rad(phase))*np.ones(len(f))
            return dict(freqs=np.asarray(f), R=abs(z), theta=np.angle(z, deg=True), X=z.real, Y=z.imag)
        ref1 = trace([1., 2., 3.], 1, 179)
        ref2 = trace([1., 2., 3.], 1, -179)
        data = trace([0., 1., 2., 3., 4.], 2, -175)
        f, amp, phase = comparison_trace(data, 'relative', baseline=[ref1, ref2])
        np.testing.assert_array_equal(f, [1, 2, 3])
        np.testing.assert_allclose(amp, 2/np.cos(np.deg2rad(1)))
        np.testing.assert_allclose(phase, 5)
        self.assertEqual(len(comparison_trace(data, 'normalized', drive=0)[0]), 0)

    def test_loader_rejects_traversal(self):
        self.directory.mkdir()
        (self.directory/'experiment.json').write_text(json.dumps(dict(version=1, runs=[dict(folder='../other')])) )
        with self.assertRaises(ValueError):
            load_experiment(self.directory)

    def test_gui_preview_run_compare_reopen_and_close_requests_stop(self):
        import resonance_gui as base
        from resonance_fpga_gui import FPGAMainWindow
        with patch.object(base, 'STATE_DIR', Path(self.temp.name)/'state'), \
             patch.object(FPGAMainWindow, '_connect_hardware', lambda w: None):
            window = FPGAMainWindow()
            try:
                window.fpga = RecordingController()
                with patch.object(window, '_parameter_configuration', return_value=(self.settings, self.params)), \
                     patch.object(SweepWorker, '_pause', lambda *args: None), \
                     patch.object(QMessageBox, 'warning', side_effect=AssertionError('unexpected GUI error')):
                    window.preview_parameter_sweep()
                    self.assertEqual(window.parameter_table.rowCount(), 2)
                    window.start_parameter_sweep(directory=self.directory)
                    self.assertFalse(window.run_sweep_btn.isEnabled())
                    self.assertFalse(window.auto_run_btn.isEnabled())
                    self.assertTrue(window.parameter_stop.isEnabled())
                    self.assertTrue(window.parameter_worker.wait(15000))
                    self.app.processEvents()
                    self.assertTrue(window.run_sweep_btn.isEnabled())
                    self.assertFalse(window.parameter_stop.isEnabled())
                    self.assertEqual(len(window.parameter_traces), 2)
                    window.parameter_display.setCurrentIndex(1)
                    window.parameter_display.setCurrentIndex(2)
                    self.assertEqual(len(window.parameter_amp.listDataItems()), 2)
                    window.open_parameter_experiment(directory=self.directory)
                    self.assertEqual(window.parameter_summary.rowCount(), 2)
                    self.assertEqual(window.tabs.currentIndex(), window.parameter_tab_index)
                    with patch.object(window, '_parameter_busy', return_value=True), \
                         patch.object(window.parameter_worker, 'stop') as stop:
                        self.assertFalse(window.close())
                        stop.assert_called_once()
            finally:
                window.fpga = None
                window.close()


if __name__ == '__main__':
    unittest.main()
