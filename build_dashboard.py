"""Export the exact fitted sklearn pipeline into a self-contained browser dashboard."""
import json
from pathlib import Path
from fraud_ml_demo import fit_experiment, FEATURES

def build():
    model, threshold, metrics = fit_experiment()
    scaler = model.named_steps["standardscaler"]
    lr = model.named_steps["logisticregression"]
    payload = {"features": FEATURES, "mean": scaler.mean_.tolist(),
               "scale": scaler.scale_.tolist(), "weights": lr.coef_[0].tolist(),
               "intercept": float(lr.intercept_[0]), "threshold": threshold,
               "metrics": metrics}
    root = Path(__file__).resolve().parent
    template = (root / "dashboard.template.html").read_text(encoding="utf-8")
    (root / "index.html").write_text(template.replace("__MODEL_PAYLOAD__", json.dumps(payload)), encoding="utf-8")

if __name__ == "__main__":
    build()
