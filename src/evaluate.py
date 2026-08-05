"""Metrics that actually matter for imbalanced credit risk.

Accuracy is nearly useless here: predicting "never defaults" scores ~92%.
Lenders care about *ranking* (can we separate good from bad?) and *catching
defaulters* (recall), because a missed defaulter costs far more than a
wrongly-flagged good customer.

  - ROC-AUC : probability a random defaulter is ranked above a random non-defaulter.
  - PR-AUC  : average precision; the honest metric on rare positives.
  - KS      : max separation between the score distributions of the two classes.
              A banking-industry staple; >0.3 is usually considered usable.
  - Gini    : 2*AUC - 1; the standard scorecard summary.
  - Recall  : share of true defaulters we actually catch (at a chosen threshold).
"""
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def ks_statistic(y_true, y_prob) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return float(np.max(tpr - fpr))


def evaluate(y_true, y_prob, threshold: float = 0.5) -> dict:
    """Compute threshold-free and threshold-based metrics in one dict."""
    y_pred = (y_prob >= threshold).astype(int)
    auc = roc_auc_score(y_true, y_prob)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "roc_auc": round(float(auc), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "ks": round(ks_statistic(y_true, y_prob), 4),
        "gini": round(2 * float(auc) - 1, 4),
        "recall": round(float(recall_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred)), 4),
        "threshold": threshold,
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
