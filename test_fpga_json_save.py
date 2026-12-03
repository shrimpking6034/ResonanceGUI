import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fpga_auto_sweep import write_json


class JSONSaveTests(unittest.TestCase):
    def test_transient_windows_lock_retries_atomic_swap(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder)/'experiment.json'
            target.write_text('{"status":"running"}', encoding='utf-8')
            original_replace = Path.replace
            calls = []
            def locked_once(source, destination):
                calls.append(source)
                if len(calls) == 1:
                    self.assertEqual(json.loads(target.read_text())['status'], 'running')
                    error = PermissionError('locked')
                    error.winerror = 32
                    raise error
                return original_replace(source, destination)
            with patch.object(Path, 'replace', locked_once), patch('fpga_auto_sweep.time.sleep') as pause:
                write_json(target, {'status':'complete'})
            self.assertEqual(len(calls), 2)
            pause.assert_called_once_with(.05)
            self.assertEqual(json.loads(target.read_text())['status'], 'complete')
            self.assertFalse(target.with_suffix('.json.tmp').exists())

    def test_persistent_denial_preserves_old_file_and_recovery_data(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder)/'experiment.json'
            target.write_text('{"status":"running"}', encoding='utf-8')
            error = PermissionError('denied')
            error.winerror = 5
            with patch.object(Path, 'replace', side_effect=error) as replace, \
                    patch('fpga_auto_sweep.time.sleep') as pause:
                with self.assertRaises(PermissionError):
                    write_json(target, {'status':'complete'})
            self.assertEqual(replace.call_count, 6)
            self.assertEqual(pause.call_count, 5)
            self.assertEqual(json.loads(target.read_text())['status'], 'running')
            self.assertEqual(json.loads(target.with_suffix('.json.tmp').read_text())['status'], 'complete')

    def test_other_io_errors_are_not_retried(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder)/'experiment.json'
            with patch.object(Path, 'replace', side_effect=OSError('disk error')) as replace, \
                    patch('fpga_auto_sweep.time.sleep') as pause:
                with self.assertRaises(OSError):
                    write_json(target, {'status':'complete'})
            replace.assert_called_once()
            pause.assert_not_called()


if __name__ == '__main__':
    unittest.main()
