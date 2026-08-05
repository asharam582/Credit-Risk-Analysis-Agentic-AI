"""Single-applicant scoring, shared by the API, the Streamlit app, and the agent.

Loads the calibrated model once and exposes `score_applicant(dict)` returning a
calibrated probability of default plus human-readable SHAP reason codes. Keeping
this in one place means the service, the demo, and the LLM agent can never drift
out of sync on how a decision is made.
"""
from functools import lru_cache

import joblib
import pandas as pd

from . import config, explain
from .data import load_data, split_data


def _humanize(feature: str) -> str:
    """Turn a transformed feature name like 'num__credit_score' into words."""
    name = feature.split("__", 1)[-1]
    return name.replace("_", " ").replace("(%)", " percent")


@lru_cache(maxsize=1)
def _load():
    """Load calibrated model (falls back to raw), plus a SHAP explainer.

    SHAP needs the underlying tree pipeline, so we also keep the raw pipeline and
    a background sample. Cached so the cost is paid once per process.
    """
    calibrated_path = config.ARTIFACTS_DIR / "model_calibrated.joblib"
    raw = joblib.load(config.MODEL_PATH)
    model = joblib.load(calibrated_path) if calibrated_path.exists() else raw

    X_train, _, _, _ = split_data(load_data())
    background = X_train.sample(200, random_state=config.RANDOM_STATE)
    explainer, names = explain.build_explainer(raw, background)
    return model, raw, explainer, names


def score_applicant(applicant: dict, threshold: float = 0.5, top_k: int = 5) -> dict:
    """Score one applicant.

    Returns probability_of_default, decision, and signed reason codes.
    Missing fields are allowed - the pipeline imputes them.
    """
    model, raw, explainer, names = _load()
    row = pd.DataFrame([applicant]).reindex(columns=config.FEATURES)

    prob = float(model.predict_proba(row)[:, 1][0])
    codes = explain.reason_codes(raw, explainer, names, row, top_k=top_k)
    for c in codes:
        c["feature"] = _humanize(c["feature"])

    return {
        "probability_of_default": round(prob, 4),
        "decision": "decline" if prob >= threshold else "approve",
        "threshold": threshold,
        "reason_codes": codes,
    }


if __name__ == "__main__":
    import json

    example = {
        "gender": "M", "owns_car": "Y", "owns_house": "Y",
        "occupation_type": "Laborers", "age": 40, "no_of_children": 1,
        "net_yearly_income": 120000, "no_of_days_employed": 1500,
        "total_family_members": 3, "migrant_worker": 0,
        "yearly_debt_payments": 20000, "credit_limit": 30000,
        "credit_limit_used(%)": 55, "credit_score": 620,
        "prev_defaults": 0, "default_in_last_6months": 0,
    }
    print(json.dumps(score_applicant(example), indent=2))
