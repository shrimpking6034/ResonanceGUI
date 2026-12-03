import json
import unittest
from dataclasses import replace
from pathlib import Path

from pll_validation import PLLValidationSettings, stability_metrics
from test_fpga_pll_refinement import FastWorker, FakeController


class ValidationTests(unittest.TestCase):
    def test_recorded_nan_attempts_compute_and_real_drift_still_fails(self):
        records = json.loads((Path(__file__).parent/"testdata/pll_stability_replays.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(sum(r["expected"] == "computed" for r in records), 9)
        for record in records:
            with self.subTest(source=record["source"]):
                reports = [stability_metrics(record["samples"][:i], PLLValidationSettings(), record["scan_duration_s"])
                           for i in range(1,len(record["samples"])+1)]
                computed = [r for r in reports if r["metrics_computed"]]
                self.assertTrue(computed)
                self.assertTrue(all(r["observation_count"] >= 5 and r["observed_window_s"] >= 4 for r in computed))
                if record["expected"] == "rejected":
                    self.assertFalse(any(r["accepted"] for r in reports))

    def test_slow_acquisition_stabilizes_and_preserves_observation_duration(self):
        class Slow(FastWorker):
            def _point(self,p,offset): pass
            def _samples(self,count=512):
                self.clock += 1.05
                return 22201.,0.
        worker = Slow(FakeController())
        report = {}
        worker._stabilize(worker.controller.last_parameters,report)
        self.assertTrue(report["accepted"])
        self.assertGreaterEqual(report["observation_count"],5)
        self.assertGreater(report["observed_window_s"],6.)

    def test_custom_limits_change_decision_without_altering_samples(self):
        samples = [dict(elapsed_s=float(i),amplitude_counts=1000.+i,amplitude_uncertainty_counts=1.) for i in range(6)]
        default = PLLValidationSettings()
        strict = stability_metrics(samples,default,20.)
        self.assertFalse(strict["accepted"])
        relaxed = stability_metrics(samples,replace(default,range_limit_fraction=.01,projected_drift_limit_fraction=.03),20.)
        self.assertTrue(relaxed["accepted"])
        self.assertEqual(strict["range_fraction"],relaxed["range_fraction"])

    def test_invalid_limits_and_inconsistent_deadlines_rejected(self):
        for changes in ({"timeout_s":float("nan")},{"timeout_s":3.},{"timeout_s":10.,"window_s":15.},
                        {"timeout_s":180.},{"minimum_observations":4}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(PLLValidationSettings(),**changes).validate()

    def test_custom_scan_drift_limit_is_applied_independently(self):
        class Drift(FastWorker):
            def _point(self,p,offset):
                self.count += 1
                return dict(amplitude_counts=1e6 if self.count <= self.points+1 else 1.02e6,
                            amplitude_uncertainty_counts=1e5)
        worker = Drift(FakeController(), validation_settings=replace(PLLValidationSettings(),scan_drift_limit_fraction=.03))
        record = dict(rows=[],range_attempt=1)
        worker._scan(worker.controller.last_parameters,1/128,record)
        self.assertAlmostEqual(record["drift"]["change_fraction"],.02)
        self.assertEqual(record["drift"]["limit_fraction"],.03)

    def test_worker_records_applied_policy_in_success_and_legacy_fields(self):
        import tempfile
        policy = replace(PLLValidationSettings(),timeout_s=60.,search_timeout_s=300.,scan_drift_limit_fraction=.02)
        with tempfile.TemporaryDirectory() as directory:
            worker = FastWorker(FakeController(),directory=directory,validation_settings=policy)
            worker.run()
            log = json.loads(next(Path(directory).glob("*.json")).read_text(encoding="utf-8"))
            self.assertTrue(log["accepted"],log["error"])
            self.assertEqual(log["validation_settings"],policy.to_dict())
            self.assertEqual(log["result"]["validation_settings"],policy.to_dict())
            self.assertEqual(log["search_timeout_s"],300.)
            self.assertEqual(log["drift_limit_fraction"],.02)

    def test_observation_shortage_has_no_placeholder_nan(self):
        samples = [dict(elapsed_s=0.,amplitude_counts=100.,amplitude_uncertainty_counts=0.)]
        result=stability_metrics(samples,PLLValidationSettings(),20.)
        self.assertFalse(result["metrics_computed"])
        self.assertEqual(result["reason"],"insufficient_observations")
        json.dumps(result,allow_nan=False)


class ValidationGUITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PyQt5.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def test_policy_roundtrip_nested_disclosures_and_diagnostic_curve(self):
        import tempfile
        from unittest.mock import patch
        import resonance_gui
        from resonance_fpga_gui import FPGAMainWindow
        from collapsible_section import CollapsibleSection
        from fpga_pll_refinement import peak_groups
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(resonance_gui,"STATE_DIR",Path(directory)), \
             patch.object(FPGAMainWindow,"_connect_hardware",lambda w:None):
            window = FPGAMainWindow()
            try:
                sections = {s.toggle.text():s for s in window.findChildren(CollapsibleSection)}
                auto = next(s for title,s in sections.items() if "Coarse" in title)
                self.assertTrue(auto.content.isHidden())
                auto.toggle.setChecked(True)
                self.assertFalse(auto.content.isHidden())
                parent = auto.parentWidget()
                while parent and not isinstance(parent,CollapsibleSection):
                    parent=parent.parentWidget()
                self.assertIsNotNone(parent)
                self.assertIn("Sweeper",parent.toggle.text())
                self.assertIn("PLL 검증 상세 설정",sections)
                self.assertIn("폐루프 step 응답 · BW 측정",sections)
                advanced = next(s for s in sections.values() if s.content is window.pressure_feedback_advanced)
                self.assertTrue(advanced.content.isHidden())
                advanced.toggle.setChecked(True)
                self.assertFalse(advanced.content.isHidden())
                window.validation_fields["range_limit_fraction"].setValue(.7)
                window.validation_fields["timeout_s"].setValue(60.)
                self.assertAlmostEqual(window._validation_settings().range_limit_fraction,.007)
                window._save_last_settings()
                window._reset_validation_settings()
                auto.toggle.setChecked(False)
                window._restore_last_settings()
                self.assertTrue(auto.toggle.isChecked())
                self.assertAlmostEqual(window._validation_settings().range_limit_fraction,.007)
                self.assertEqual(window._validation_settings().timeout_s,60.)
                rows = [dict(offset_turns=float(x),amplitude_counts=float(1000-10*x*x),
                             amplitude_uncertainty_counts=.2) for x in range(-2,3)]
                window._show_validation_diagnostic(dict(kind="peak_scan",rows=rows,geometry=peak_groups(rows),measurement_round=1))
                window._show_validation_diagnostic(dict(kind="selected_peak",peak=rows[2]))
                self.assertEqual(len(window.validation_peak_plot.listDataItems()),3)
                self.assertIn("counts",window.validation_peak_detail.text())
                window.validation_fields["timeout_s"].setValue(200.)
                with self.assertRaises(ValueError):
                    window._validation_settings()
                metadata = window._capture_measurement_metadata(False)
                self.assertEqual(metadata["FPGA_PLL_configured_validation_settings"]["timeout_s"],200.)
                self.assertIsNone(metadata["FPGA_PLL_validation_settings"])
                window._restore_validation_settings({})
                self.assertEqual(window._validation_settings(),PLLValidationSettings())
            finally:
                window.settings_save_timer.stop()
                window.close()
