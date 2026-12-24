"""Export the exact fitted sklearn pipeline into a self-contained browser dashboard."""
import json
from pathlib import Path
from fraud_ml_demo import fit_experiment, FEATURES

def build():
    root = Path(__file__).resolve().parent
    template = (root / "dashboard.template.html").read_text(encoding="utf-8")
    marker = "__MODEL_PAYLOAD__"
    if template.count(marker) != 1:
        raise ValueError("Expected exactly one __MODEL_PAYLOAD__ marker in dashboard template.")
    model, threshold, metrics = fit_experiment()
    scaler = model.named_steps["standardscaler"]
    lr = model.named_steps["logisticregression"]
    payload = {"features": FEATURES, "mean": scaler.mean_.tolist(),
               "scale": scaler.scale_.tolist(), "weights": lr.coef_[0].tolist(),
               "intercept": float(lr.intercept_[0]), "threshold": threshold,
               "metrics": metrics}
    matrix = metrics["confusion_matrix"]
    display = {
        "ROWS": f"{sum(metrics[k] for k in ('train_rows', 'validation_rows', 'test_rows')):,}",
        "TEST_ROWS": f"{metrics['test_rows']:,}",
        "AUC": f"{metrics['test_roc_auc']:.3f}",
        "PRECISION": f"{metrics['test_precision'] * 100:.1f}",
        "RECALL": f"{metrics['test_recall'] * 100:.1f}",
        "THRESHOLD": f"{threshold * 100:.1f}",
        "TN": f"{matrix['true_negative']:,}",
        "FP": f"{matrix['false_positive']:,}",
        "FN": f"{matrix['false_negative']:,}",
        "TP": f"{matrix['true_positive']:,}",
    }
    for key, value in display.items():
        template = template.replace(f"__{key}__", value)
    (root / "index.html").write_text(
        template.replace(marker, json.dumps(payload)), encoding="utf-8")

if __name__ == "__main__":
    build()
