"""Population Stability Index (PSI) - the credit-industry drift metric.

Once a scorecard is live, the question is not "is it accurate?" but "is the
population it scores today still the population it was trained on?". PSI compares
the distribution of a score (or feature) between a reference sample (training)
and a current sample (production). It is THE standard monitoring metric in
banking model risk management.

Rule of thumb:
    PSI < 0.10  -> stable, no action
    0.10-0.25   -> moderate shift, investigate
    PSI > 0.25  -> major shift, model likely needs recalibration/retraining

Here we demonstrate it by simulating drift on the test set and showing PSI reacts.

Run:  python -m src.monitor
"""
import numpy as np

from . import config


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """PSI between two 1-D samples using quantile bins from the reference."""
    # quantile edges from reference so each reference bin holds ~equal mass
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf  # catch out-of-range in current

    ref_pct = np.histogram(reference, bins=edges)[0] / len(reference)
    cur_pct = np.histogram(current, bins=edges)[0] / len(current)

    # avoid log(0) / divide-by-zero on empty bins
    eps = 1e-6
    ref_pct = np.clip(ref_pct, eps, None)
    cur_pct = np.clip(cur_pct, eps, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def _band(v: float) -> str:
    return "stable" if v < 0.10 else "moderate shift" if v < 0.25 else "major shift"


def main():
    import joblib

    from .data import load_data, split_data

    model = joblib.load(config.MODEL_PATH)
    X_train, X_test, _, _ = split_data(load_data())

    ref_scores = model.predict_proba(X_train)[:, 1]
    cur_scores = model.predict_proba(X_test)[:, 1]
    val = psi(ref_scores, cur_scores)
    print(f"PSI (train vs test scores)          : {val:.4f}  -> {_band(val)}")

    # simulate drift: shift every applicant's credit_score down by 80 points
    X_drift = X_test.copy()
    X_drift["credit_score"] = X_drift["credit_score"] - 80
    drift_scores = model.predict_proba(X_drift)[:, 1]
    val_d = psi(ref_scores, drift_scores)
    print(f"PSI after simulated -80 score drift : {val_d:.4f}  -> {_band(val_d)}")


if __name__ == "__main__":
    main()
