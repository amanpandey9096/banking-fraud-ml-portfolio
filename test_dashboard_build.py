"""The exported dashboard must reflect a newly trained model."""
import re, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import build_dashboard
from fraud_ml_demo import fit_experiment
ROOT = Path(__file__).resolve().parent
class BuildTests(unittest.TestCase):
    def test_retrained_dashboard_metrics_match_payload(self):
        model, threshold, metrics = fit_experiment(n=4000, seed=17)
        with tempfile.TemporaryDirectory() as d:
            temp = Path(d)
            (temp/"dashboard.template.html").write_text((ROOT/"dashboard.template.html").read_text())
            with patch.object(build_dashboard, "__file__", str(temp/"build_dashboard.py")), patch.object(build_dashboard, "fit_experiment", return_value=(model,threshold,metrics)):
                build_dashboard.build()
            html=(temp/"index.html").read_text()
            values=re.findall(r'<div class="card"><h3>[^<]+</h3><strong>([^<]+)</strong>',html)
            self.assertEqual(values,[f"{sum(metrics[k] for k in ('train_rows','validation_rows','test_rows')):,}",f"{metrics['test_roc_auc']:.3f}",f"{metrics['test_precision']*100:.1f}%",f"{metrics['test_recall']*100:.1f}%"])
            cells=re.findall(r'<div class="cell(?: miss)?"><strong>([^<]+)</strong>',html)
            self.assertEqual(cells,[f"{metrics['confusion_matrix'][k]:,}" for k in ("true_negative","false_positive","false_negative","true_positive")])
            self.assertIn(f"Threshold {threshold*100:.1f}%",html)
            self.assertIn(f"left:{threshold*100:.1f}%",html)
            self.assertIn(f"{metrics['test_rows']:,} held-out examples",html)
            self.assertIn(f"{metrics['test_rows']:,} unseen synthetic transactions",html)
if __name__=="__main__": unittest.main(verbosity=2)
