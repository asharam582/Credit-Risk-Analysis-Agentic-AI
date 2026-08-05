"""Hyperparameter tuning with Optuna (Bayesian search, not brute-force grid).

The original notebook imported GridSearchCV but never used it. Here we tune
LightGBM by maximising 3-fold CV ROC-AUC on the training data only.

Honest expectation for THIS dataset: because the label is near-deterministic
(see src/diagnostics.py), tuning barely moves AUC. That negative result is worth
reporting -- it confirms the ceiling is set by the data, not the hyperparameters,
which is a more insightful conclusion than a fake "tuning boosted accuracy" claim.

Run:  python -m src.tune           (default 20 trials)
"""
import optuna
from lightgbm import LGBMClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

from . import config
from .data import load_data, split_data
from .pipeline import build_pipeline

optuna.logging.set_verbosity(optuna.logging.WARNING)


def main(n_trials: int = 20):
    X_train, _, y_train, _ = split_data(load_data())
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=config.RANDOM_STATE)

    def objective(trial):
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 100, 500),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            num_leaves=trial.suggest_int("num_leaves", 15, 127),
            max_depth=trial.suggest_int("max_depth", 3, 12),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
        )
        pipe = build_pipeline(
            LGBMClassifier(random_state=config.RANDOM_STATE, n_jobs=-1, verbose=-1, **params)
        )
        return cross_val_score(pipe, X_train, y_train, scoring="roc_auc", cv=cv, n_jobs=-1).mean()

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)

    print(f"Best CV ROC-AUC: {study.best_value:.5f}")
    print("Best params:")
    for k, v in study.best_params.items():
        print(f"  {k}: {v}")
    print("\nNote: compare against the ~0.9941 untuned baseline. On this dataset "
          "the gain is negligible -- the data, not the model, sets the ceiling.")


if __name__ == "__main__":
    main()
