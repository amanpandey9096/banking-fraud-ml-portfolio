"""Educational fraud classification on generated transactions; no real bank data."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, confusion_matrix, precision_score, recall_score,
    f1_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["log_amount", "recent_transaction_count", "new_device",
            "distance_from_usual_location", "account_age_days"]
SEED = 42


def synthetic_transactions(n=8000, seed=SEED):
    """Toy population with overlapping classes and probabilistic labels."""
    rng = np.random.default_rng(seed)
    x = np.column_stack([
        rng.normal(4, 1.1, n),
        rng.poisson(2.1, n),
        rng.binomial(1, .16, n),
        rng.gamma(2, 7, n),
        rng.integers(1, 1400, n),
    ]).astype(float)
    logit = (-5.1 + .55 * (x[:, 0] - 4)
             + .40 * x[:, 1] + 1.0 * x[:, 2]
             + .04 * x[:, 3] - .0008 * x[:, 4]
             + rng.normal(0, .65, n))
    probability = 1 / (1 + np.exp(-logit))
    return x, rng.binomial(1, probability).astype(int)


def fit_experiment(n=8000, seed=SEED):
    x, y = synthetic_transactions(n, seed)
    try:
        x_dev, x_test, y_dev, y_test = train_test_split(
            x, y, test_size=.2, stratify=y, random_state=seed)
        x_train, x_val, y_train, y_val = train_test_split(
            x_dev, y_dev, test_size=.25, stratify=y_dev, random_state=seed)
    except ValueError as exc:
        raise ValueError(
            "Cannot create stratified splits with both classes; increase n."
        ) from exc

    for name, labels in (("training", y_train), ("validation", y_val),
                         ("test", y_test)):
        if np.unique(labels).size != 2:
            raise ValueError(
                f"The {name} split must contain both classes; increase n."
            )
    model = make_pipeline(StandardScaler(), LogisticRegression(
        class_weight="balanced", max_iter=1000, random_state=seed))
    model.fit(x_train, y_train)
    val_scores = model.predict_proba(x_val)[:, 1]
    thresholds = np.arange(.05, .951, .025)
    threshold = float(max(thresholds, key=lambda t: f1_score(
        y_val, val_scores >= t, zero_division=0)))
    scores = model.predict_proba(x_test)[:, 1]
    pred = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    metrics = {
        "dataset": "synthetic demonstration; not real banking data",
        "seed": seed, "train_rows": len(y_train), "validation_rows": len(y_val),
        "test_rows": len(y_test), "test_fraud_rate": float(y_test.mean()),
        "model": "class-weighted logistic regression, standardized features",
        "threshold_selected_on_validation": round(threshold, 3),
        "test_precision": float(precision_score(y_test, pred, zero_division=0)),
        "test_recall": float(recall_score(y_test, pred, zero_division=0)),
        "test_f1": float(f1_score(y_test, pred, zero_division=0)),
        "test_roc_auc": float(roc_auc_score(y_test, scores)),
        "test_average_precision": float(average_precision_score(y_test, scores)),
        "confusion_matrix": {"true_negative": int(tn), "false_positive": int(fp),
                             "false_negative": int(fn), "true_positive": int(tp)},
        "standardized_coefficients": dict(zip(FEATURES,
            model.named_steps["logisticregression"].coef_[0].tolist())),
        "limitation": "Synthetic labels follow a known artificial process. Metrics do not establish real-world performance or calibration."
    }

    return model, threshold, metrics


def run_experiment(n=8000, seed=SEED):
    return fit_experiment(n, seed)[2]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("ml_results.json"))
    args = parser.parse_args()
    result = run_experiment()
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
