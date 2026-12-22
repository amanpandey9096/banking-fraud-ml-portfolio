import unittest
import numpy as np
from fraud_ml_demo import synthetic_transactions, run_experiment

class DemonstrationTests(unittest.TestCase):
    def test_data_is_reproducible_and_binary(self):
        x, y = synthetic_transactions(1000, 42)
        x2, y2 = synthetic_transactions(1000, 42)
        self.assertEqual(x.shape, (1000, 5))
        self.assertTrue(np.array_equal(x, x2) and np.array_equal(y, y2))
        self.assertEqual(set(y), {0, 1})
    def test_holdout_metrics_are_valid(self):
        result = run_experiment()
        self.assertEqual(result["train_rows"] + result["validation_rows"] + result["test_rows"], 8000)
        self.assertEqual(sum(result["confusion_matrix"].values()), result["test_rows"])
        for key in ("test_precision", "test_recall", "test_f1", "test_roc_auc", "test_average_precision"):
            self.assertTrue(0 <= result[key] <= 1)
        self.assertGreater(result["test_roc_auc"], .5)
    def test_seed_reproduces_report(self):
        self.assertEqual(run_experiment(), run_experiment())

if __name__ == "__main__":
    unittest.main()
