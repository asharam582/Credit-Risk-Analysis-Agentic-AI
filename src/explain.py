"""SHAP explainability + per-applicant reason codes.

Two audiences:
  - Global (model-level): which features drive risk overall? For a tree model on
    this data we EXPECT `credit_score` to dominate, which corroborates the
    diagnostics finding.
  - Local (applicant-level): for a single decision, which features pushed the
    risk up or down, and by how much? These signed contributions become the
    "reason codes" that regulation (ECOA/FCRA adverse-action notices) requires,
    and that the Phase 4 LLM agent turns into plain English.

We use SHAP's TreeExplainer on the fitted tree model. Because our estimator is a
Pipeline (preprocess -> smote -> model), we transform inputs with the fitted
preprocessor first, then explain the bare model on the transformed feature space.
"""
import numpy as np

from . import config


def _feature_names(pipeline) -> list:
    """Recover post-transform feature names from the fitted ColumnTransformer."""
    return list(pipeline.named_steps["preprocess"].get_feature_names_out())


def _transform(pipeline, X):
    return pipeline.named_steps["preprocess"].transform(X)


def build_explainer(pipeline, X_background):
    """Create a SHAP TreeExplainer around the pipeline's tree model."""
    import shap

    model = pipeline.named_steps["model"]
    Xt = _transform(pipeline, X_background)
    return shap.TreeExplainer(model), _feature_names(pipeline)


def reason_codes(pipeline, explainer, feature_names, X_row, top_k: int = 5) -> list:
    """Signed top-k SHAP contributions for one applicant.

    Returns list of dicts: {feature, shap_value, direction}. Positive shap_value
    pushes toward default (higher risk); negative pushes toward approval.
    """
    Xt = _transform(pipeline, X_row)
    sv = explainer.shap_values(Xt)
    # binary classifiers may return a list [class0, class1]; take class 1
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.asarray(sv).reshape(len(feature_names))

    order = np.argsort(-np.abs(sv))[:top_k]
    return [
        {
            "feature": feature_names[i],
            "shap_value": round(float(sv[i]), 4),
            "direction": "increases_risk" if sv[i] > 0 else "decreases_risk",
        }
        for i in order
    ]


def global_importance(pipeline, X_sample, top_k: int = 10) -> list:
    """Mean |SHAP| per feature across a sample — the global driver ranking."""
    explainer, names = build_explainer(pipeline, X_sample)
    Xt = _transform(pipeline, X_sample)
    sv = explainer.shap_values(Xt)
    if isinstance(sv, list):
        sv = sv[1]
    mean_abs = np.abs(np.asarray(sv)).mean(axis=0)
    order = np.argsort(-mean_abs)[:top_k]
    return [{"feature": names[i], "mean_abs_shap": round(float(mean_abs[i]), 4)} for i in order]


if __name__ == "__main__":
    import joblib

    from .data import load_data, split_data

    pipe = joblib.load(config.MODEL_PATH)
    X_train, X_test, _, _ = split_data(load_data())
    sample = X_test.sample(500, random_state=config.RANDOM_STATE)

    print("=== Global drivers (mean |SHAP|) ===")
    for row in global_importance(pipe, sample):
        print(f"  {row['feature']:35s} {row['mean_abs_shap']}")

    print("\n=== Reason codes for one applicant ===")
    explainer, names = build_explainer(pipe, sample)
    one = X_test.iloc[[0]]
    for rc in reason_codes(pipe, explainer, names, one):
        print(f"  {rc['feature']:35s} {rc['shap_value']:+.4f}  {rc['direction']}")
