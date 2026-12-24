"""Local practice regression tests: invalid splits and incomplete dashboard export."""
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import build_dashboard
from fraud_ml_demo import fit_experiment, run_experiment, synthetic_transactions

class Day02Tests(unittest.TestCase):
    def test_rejects_one_class_holdout(self):
        # n=50, seed=2 generates just two positive labels.
        _, y = synthetic_transactions(50, 2)
        self.assertEqual(int(y.sum()), 2)
        with self.assertRaisesRegex(ValueError, "both classes"):
            fit_experiment(n=50, seed=2)

    def test_regular_experiment_still_produces_finite_metrics(self):
        report = run_experiment()
        self.assertTrue(math.isfinite(report["test_roc_auc"]))
        self.assertAlmostEqual(report["test_roc_auc"], 0.733, places=3)

    def test_missing_model_marker_keeps_previous_dashboard(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/"dashboard.template.html").write_text("<html><script>const MODEL=undefined;</script></html>")
            output = root/"index.html"
            output.write_text("previous dashboard")
            with patch.object(build_dashboard, "__file__", str(root/"build_dashboard.py")):
                with self.assertRaisesRegex(ValueError, "MODEL_PAYLOAD"):
                    build_dashboard.build()
            self.assertEqual(output.read_text(), "previous dashboard")

    def test_template_with_one_marker_builds(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/"dashboard.template.html").write_text("<html><script>const MODEL=__MODEL_PAYLOAD__;</script></html>")
            with patch.object(build_dashboard, "__file__", str(root/"build_dashboard.py")):
                build_dashboard.build()
            html=(root/"index.html").read_text()
            self.assertIn('"weights"', html)
            self.assertNotIn("__MODEL_PAYLOAD__", html)

if __name__=="__main__": unittest.main(verbosity=2)
