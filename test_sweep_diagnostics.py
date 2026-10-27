import unittest
import tempfile
from pathlib import Path
import numpy as np
from sweep_diagnostics import signal_diagnostics, save_diagnostics, DIAGNOSTIC_KEYS


class DiagnosticsTests(unittest.TestCase):
    def test_completed_manual_sweep_preserves_raw_and_exports_all_points(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from resonance_gui import MainWindow
        from resonance_fpga_gui import FPGAMainWindow
        count = 2000
        data = {k: np.ones(count) for k in ('R', 'theta', 'X', 'Y', 'X_sem', 'Y_sem', 'n_samples')}
        data['freqs'] = np.linspace(58000, 62000, count)
        data.update({k: np.ones(count) for k in DIAGNOSTIC_KEYS})
        data.update(raw_diag_X=np.array([1., -1.]), raw_diag_Y=np.zeros(2),
                    raw_diag_offsets=np.array([0, 2]), raw_diag_point_index=np.array([0]))
        window = SimpleNamespace(**{k: Mock() for k in ('run_sweep_btn', 'stop_sweep_btn',
            'sweep_amp_curve', 'sweep_phase_curve', 'detect_peaks', '_save_last_sweep')})
        MainWindow.on_sweep_finished(window, data)
        self.assertEqual(len(window.sweep_metadata['freqs']), count)
        np.testing.assert_array_equal(window.sweep_metadata['raw_diag_X'], [1, -1])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'sweep.csv'
            with patch('resonance_fpga_gui.QFileDialog.getSaveFileName', return_value=(str(path), '')):
                FPGAMainWindow.export_sweep_csv(window)
            import csv
            with path.open(encoding='utf-8-sig') as f:
                rows = list(csv.reader(f))
            self.assertEqual(len(rows) - 3, count)
            self.assertAlmostEqual(float(rows[-1][0]), 62000)
            self.assertTrue(path.with_name('sweep_diagnostics.csv').exists())
            self.assertTrue(path.with_name('sweep_diagnostic_iq.npz').exists())

    def test_phase_cancellation_is_distinct_from_signal_loss(self):
        magnitude, coherence, flags = signal_diagnostics(np.array([10., -10.]))
        self.assertEqual(magnitude, 10)
        self.assertEqual(coherence, 0)
        self.assertTrue(flags & 1)
        magnitude, coherence, flags = signal_diagnostics(np.array([.01, .01]), 10)
        self.assertEqual(magnitude, .01)
        self.assertEqual(coherence, 1)
        self.assertTrue(flags & 2)

    def test_save_raw_and_per_point_diagnostics(self):
        with tempfile.TemporaryDirectory() as folder:
            data = {'freqs': np.array([100.]), **{k: np.array([0.]) for k in DIAGNOSTIC_KEYS},
                    'raw_diag_X': np.array([1., -1.]), 'raw_diag_offsets': np.array([0, 2])}
            path = Path(folder) / 'sweep.csv'
            save_diagnostics(path, data)
            self.assertIn('coherence', path.with_name('sweep_diagnostics.csv').read_text(encoding='utf-8-sig'))
            with np.load(path.with_name('sweep_diagnostic_iq.npz')) as raw:
                np.testing.assert_array_equal(raw['raw_diag_X'], [1., -1.])

