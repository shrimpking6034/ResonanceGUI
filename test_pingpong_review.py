from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pingpong_review import blocks, read_metadata


class PingPongMetadataTests(unittest.TestCase):
    def test_long_detector_history_does_not_limit_review_import(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "raw.csv"
            source.write_text(
                '# Metadata,Particle_detector_analysis_ends_s,"['
                + "0.25," * 30000 + '0.5]"\n'
                '# Metadata,SessionID,session_1\n'
                '# Metadata,Measurement_start_timestamp_local,2026-11-25T13:46:02+09:00\n'
                'Time_s,Frequency_Hz,PressureCommand_A_V,PressureCommand_B_V\n'
                '0,40750,0.11,0.09\n',
                encoding="utf-8-sig",
            )
            self.assertEqual(read_metadata(source), {
                "SessionID": "session_1",
                "Measurement_start_timestamp_local": "2026-11-25T13:46:02+09:00",
            })
            (samples, legs), = blocks(source)
            self.assertEqual(samples[:, 0].tolist(), [0., 40750., .11, .09])
            self.assertEqual(legs.tolist(), [0])


if __name__ == "__main__":
    unittest.main()
