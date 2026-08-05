"""Probability calibration.

Why this matters here specifically: we train on SMOTE-balanced data (50/50), but
reality is 8% default. A model trained on balanced data outputs probabilities
skewed toward 0.5 -- so "predicted probability 0.30" does NOT mean "30% chance of
default". For a *scoring* system that is unacceptable: the score has to mean what
it says (for pricing, expected-loss, cut-off decisions).

Calibration learns a monotonic mapping from raw model output to true probability,
fit on a held-out calibration slice of REAL (non-resampled) data. We report the
Brier score (lower = better-calibrated) before and after, plus a reliability
curve saved to artifacts/.

Run:  python -m src.calibrate
"""
import matplotlib

matplotlib.use("Agg")  # headless: save PNGs, never open a window
import matplotlib.pyplot as plt
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import train_test_split

from . import config
from .data import load_data, split_data
from .pipeline import build_pipeline


def main():
    X_train_full, X_test, y_train_full, y_test = split_data(load_data())

    # carve a calibration slice out of training data (real base rate, unseen by fit)
    X_fit, X_cal, y_fit, y_cal = train_test_split(
        X_train_full, y_train_full,
        test_size=0.25, stratify=y_train_full, random_state=config.RANDOM_STATE,
    )

    base = build_pipeline(LGBMClassifier(n_estimators=300, random_state=config.RANDOM_STATE,
                                         n_jobs=-1, verbose=-1))
    base.fit(X_fit, y_fit)

    # isotonic calibration on the already-fit pipeline using the calibration
    # slice. sklearn 1.6+ replaces cv="prefit" with FrozenEstimator: it freezes
    # the fitted pipeline so calibration only learns the probability mapping.
    calibrated = CalibratedClassifierCV(FrozenEstimator(base), method="isotonic")
    calibrated.fit(X_cal, y_cal)

    p_base = base.predict_proba(X_test)[:, 1]
    p_cal = calibrated.predict_proba(X_test)[:, 1]
    brier_base = brier_score_loss(y_test, p_base)
    brier_cal = brier_score_loss(y_test, p_cal)
    print(f"Brier (raw)        : {brier_base:.4f}")
    print(f"Brier (calibrated) : {brier_cal:.4f}   (lower is better)")

    # reliability curve
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", label="perfectly calibrated")
    for p, name in [(p_base, "raw"), (p_cal, "calibrated")]:
        frac_pos, mean_pred = calibration_curve(y_test, p, n_bins=10, strategy="quantile")
        ax.plot(mean_pred, frac_pos, marker="o", label=name)
    ax.set_xlabel("mean predicted probability")
    ax.set_ylabel("observed default rate")
    ax.set_title("Reliability curve")
    ax.legend()
    out = config.ARTIFACTS_DIR / "calibration.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    print(f"Saved reliability curve -> {out}")

    import joblib
    joblib.dump(calibrated, config.ARTIFACTS_DIR / "model_calibrated.joblib")
    print("Saved calibrated model -> artifacts/model_calibrated.joblib")


if __name__ == "__main__":
    main()
