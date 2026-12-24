# Banking Fraud Detection | Explainable ML Learning Project

**Aman Pandey — B.Tech CSE, NIET · AI/ML elective**

An educational prototype exploring how to identify suspicious transactions and communicate uncertainty. It is intentionally a **synthetic-data experiment**, not a production banking service.

## What is available

- `fraud_ml_demo.py`: reproducible machine-learning baseline with synthetic transactions, class-weighted logistic regression, standardized features and separate train/validation/test sets.
- `ml_results.json`: actual holdout evaluation and coefficient report.
- `test_fraud_ml_demo.py`: automated checks for reproducibility, data shape and evaluation consistency.

- `index.html`: interactive, self-contained dashboard that runs the exact fitted logistic-regression model in your browser.
- `build_dashboard.py` and `dashboard.template.html`: regenerate the dashboard from the fitted model.

## Try the dashboard

Open `index.html` in your browser (no server or account needed). Try Routine example and Higher-risk example, or enter fictional transaction details, then select Analyze transaction. The dashboard uses the exported scaler, weights, intercept and validation threshold from the reproducible experiment. Inputs stay on your device. Scores are not calibrated probabilities; the review flag is not a real banking decision.

To regenerate, run `python build_dashboard.py` after installing the dependencies.

## Reproduce

Requires Python 3 and the dependencies in `requirements-ml.txt`.

```bash
python -m venv .venv
# Activate .venv on your platform
python -m pip install -r requirements-ml.txt
python fraud_ml_demo.py
python -m unittest -v test_fraud_ml_demo.py
```

## Method and measured results

Generate 8,000 artificial transactions, split them 60/20/20, fit a standardized logistic-regression pipeline on training data, and select the decision threshold on validation F1. Evaluate once on held-out test data. Inputs include synthetic transaction amount, recent activity, new-device indicator, distance from usual location and account age. No real financial data is used.

| Held-out measure | Result |
| --- | ---: |
| Test transactions | 1,600 |
| Fraud prevalence | 3.25% |
| ROC-AUC | 0.733 |
| Average precision | 0.113 |
| Precision | 9.63% |
| Recall | 25.00% |
| F1 | 0.139 |

Confusion matrix: 1,426 true negatives, 122 false positives, 39 false negatives, 13 true positives.

Precision and recall are deliberately reported rather than relying on misleading accuracy for an imbalanced task. The moderate scores highlight why false positives, missed fraud and threshold selection matter.

## What I would improve next

1. Evaluate on a licensed, de-identified real-world dataset with a time-based split.
2. Compare calibrated logistic regression with stronger models and select thresholds based on review costs.
3. Investigate privacy controls and authentication before considering a real deployment.

## Limitations

Synthetic labels are generated from an artificial probability model; the numbers do not establish real-world accuracy, calibration, fairness or fraud prevention. The demo is for learning only; it must not be used for financial decisions. Work is AI-assisted and intended to be studied, tested and explained by the author.


## Regression checks

The dashboard and experiment validation were hardened through AI-assisted
bug-fix practice: stale scores are cleared when inputs change, rendered metrics
come from the fitted experiment, split validation rejects one-class subsets,
and a malformed template cannot overwrite the existing dashboard.

After installing the Python dependencies:

```sh
python build_dashboard.py
python -m unittest -v test_fraud_ml_demo test_dashboard_build test_day02
node --test test_dashboard_regressions.js
```

The JavaScript test runs the generated scoring script in a small DOM stub;
it does not replace real browser testing.
