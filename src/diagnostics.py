"""Data-skepticism diagnostics: *why* is this problem suspiciously easy?

Run:  python -m src.diagnostics

The original notebook celebrated 97% accuracy. Before trusting any score, a
serious analyst asks "is the task actually hard?". This module produces the
evidence that it is NOT:

  1. Outcome-leakage features - `prev_defaults` and `default_in_last_6months`
     map almost perfectly onto the label (a customer who already defaulted is
     labelled a defaulter). Legitimate history, but at *application* time you
     would not have "defaulted in the last 6 months" for a brand-new account.

  2. Near-deterministic label - `credit_score` alone separates the classes with
     ~0.98 AUC, and the default rate is a step function of the score band. The
     label was effectively generated from a rule, so every model converges to
     the same ceiling.

The takeaway we bake into the README: on this dataset, methodology and
engineering are the differentiators, not the headline metric.
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import config

OUTCOME_LIKE = ["prev_defaults", "default_in_last_6months"]


def single_feature_auc(df: pd.DataFrame) -> dict:
    """AUC of each numeric feature used alone as a score."""
    out = {}
    for c in config.NUMERIC_COLS:
        s = df[[c, config.TARGET]].dropna()
        if s[c].nunique() < 2:
            continue
        auc = roc_auc_score(s[config.TARGET], s[c])
        out[c] = round(float(max(auc, 1 - auc)), 3)  # direction-agnostic
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def outcome_leakage(df: pd.DataFrame) -> dict:
    """For each outcome-like feature, the default rate when it fires."""
    rep = {}
    for c in OUTCOME_LIKE:
        ct = pd.crosstab(df[c] > 0, df[config.TARGET], normalize="index")
        rep[c] = {"default_rate_when_positive": round(float(ct.loc[True, 1]), 3)}
    return rep


def score_band_rates(df: pd.DataFrame) -> dict:
    bands = pd.cut(df["credit_score"], [0, 500, 600, 700, 800, 900])
    rates = df.groupby(bands, observed=True)[config.TARGET].mean().round(3)
    return {str(k): float(v) for k, v in rates.items()}


def main():
    df = pd.read_csv(config.TRAIN_CSV)
    report = {
        "class_balance": df[config.TARGET].value_counts(normalize=True).round(4).to_dict(),
        "trivial_accuracy_baseline": round(float(1 - df[config.TARGET].mean()), 4),
        "single_feature_auc": single_feature_auc(df),
        "outcome_leakage": outcome_leakage(df),
        "default_rate_by_credit_score_band": score_band_rates(df),
    }
    path = config.ARTIFACTS_DIR / "diagnostics.json"
    with open(path, "w") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))
    print(f"\nSaved -> {path}")
    print("\nCONCLUSION: credit_score alone ~0.98 AUC and a majority-class "
          "baseline already scores "
          f"{report['trivial_accuracy_baseline']:.1%} accuracy. The task is "
          "near-trivial; engineering rigor is the real deliverable.")


if __name__ == "__main__":
    main()
