# Credit Risk Analysis with Agentic AI
### A production-grade, leakage-free, explainable credit-default scoring system — with an LLM agent that writes regulator-style decision letters.

> **TL;DR** — Most public solutions to this dataset brag about "97% accuracy." This project shows *why that number is misleading*, rebuilds the model the right way (leakage-free, calibrated, cross-validated), and wraps it in everything a real lender needs: explainable reason codes, drift monitoring, a REST API, an interactive demo, Docker, and an AI agent that turns model outputs into plain-English adverse-action notices.

---

## Problem statement

Financial institutions must estimate the probability that a borrower will **default on a credit card**, then turn that probability into a fair, explainable, and *defensible* accept/decline decision. Two things make this hard in practice — and both are usually ignored in tutorial-grade solutions:

1. **The metric trap.** Defaults are rare (~8% of applicants). A model that blindly predicts "never defaults" already scores **91.9% accuracy** while catching *zero* defaulters. Optimising or reporting accuracy is therefore meaningless.
2. **The explainability mandate.** Under US lending regulation (ECOA / FCRA), a declined applicant is legally owed a clear statement of the **principal reasons**. A black-box score is not enough — you must be able to say *why*.

This project treats credit scoring as the engineering problem it actually is, not a leaderboard game.

---

## Why this is different from every other "97% accuracy" notebook

Before trusting any score, this project **audits the data** (`src/diagnostics.py`) and demonstrates the headline number is an artifact, not an achievement:

| Finding | Evidence |
|---|---|
| The task is near-trivial | `credit_score` **alone** separates defaulters with **0.98 AUC** |
| The label is nearly a rule | default rate is a step function: score <600 → **100%**, 600–700 → 20%, >700 → **0%** |
| Two features leak the outcome | `prev_defaults ≥ 1` and `default_in_last_6months = 1` → **100%** default |
| "97% accuracy" is barely above trivial | majority-class baseline is already **91.9%** |

**Conclusion:** on this dataset, every model from logistic regression to XGBoost converges to ~0.99 AUC because the boundary is trivial. So the deliverable here is not a bigger number — it's **engineering rigor**: doing the modelling *correctly* and building the system *completely*.

### Leakage fixed vs. the typical approach
| Typical notebook | This project |
|---|---|
| Imputes missing values grouped **by the target** (leakage) | All imputation fit **inside a Pipeline, on training folds only** |
| WOE-bins / scales on the **full dataset before splitting** (leakage) | Split **first**; every transform learned after the split |
| Tunes KNN `k` on the **test set** (leakage) | Hyperparameters tuned on **CV within training data** only |
| Reports **accuracy** | Reports **ROC-AUC / PR-AUC / KS / Gini / recall** |
| Uncalibrated probabilities from SMOTE-balanced data | **Isotonic calibration** back to the true 8% base rate |

---

## What's inside

**Modelling (`src/`)**
- `data.py` — load + **split before any fitting** (kills the most common leak)
- `pipeline.py` — `ColumnTransformer` (impute → scale / one-hot) → **SMOTE inside an imblearn Pipeline** → model, so cross-validation never leaks
- `evaluate.py` — the metrics that matter on imbalanced data (AUC, PR-AUC, **KS**, Gini, recall)
- `train.py` — 5-fold stratified CV, model bake-off, saves the production model
- `tune.py` — **Optuna** Bayesian hyperparameter search (honestly reports that tuning can't beat a data-bound ceiling)
- `diagnostics.py` — the data audit described above
- `explain.py` — **SHAP** global drivers + signed per-applicant **reason codes**
- `calibrate.py` — **isotonic calibration** + reliability curve (Brier score **0.0178 → 0.0136**)
- `monitor.py` — **Population Stability Index (PSI)**, the banking-standard drift metric
- `inference.py` — one shared scoring function used by the API, the app, and the agent

**Serving & demo**
- `api/main.py` — **FastAPI** service: `POST /score` → calibrated probability + reason codes (+ optional plain-English notice). Interactive docs at `/docs`.
- `app/streamlit_app.py` — **Streamlit** UI: enter an applicant, get a decision, the reasons, and the letter
- `Dockerfile` — containerised API

**Agentic AI (`agent/`)**
- `adverse_action.py` — an LLM agent (local, via **Ollama** — no API key, data never leaves the machine) that turns SHAP reason codes into a compliant, human-readable **adverse-action notice**. Detects model refusals and **always falls back** to a deterministic template, so the system never fails to produce a notice.

---

## Model choice (an engineering decision, documented)
All candidate models tie at ~**0.9948** test AUC — within noise of each other. Rather than pick the top decimal, the production model is **LightGBM**, chosen because it delivers the same AUC with **far faster SHAP explainability and inference latency** — the things that actually matter in a real-time scoring service.

| Model | Test ROC-AUC |
|---|---|
| Logistic Regression | 0.9935 |
| Random Forest | 0.9948 |
| XGBoost | 0.9948 |
| **LightGBM** ✅ (production) | 0.9948 |

---

## Architecture

```
                 ┌──────────────────────────────────────────────┐
 applicant ─────▶│  inference.score_applicant()                 │
                 │  ┌────────────┐   ┌────────┐   ┌───────────┐  │
                 │  │ Pipeline   │──▶│ SHAP   │──▶│ calibrated│  │
                 │  │ (impute/   │   │ reason │   │ probability│ │
                 │  │  encode)   │   │ codes  │   └───────────┘  │
                 │  └────────────┘   └────────┘                  │
                 └───────┬───────────────┬──────────────────────┘
                         │               │
              FastAPI /score      Streamlit demo
                         │               │
                         ▼               ▼
                 agent.adverse_action  →  LLM (local Ollama) → plain-English notice
                                          (deterministic fallback if unavailable)
```

---

## Quickstart

```bash
# 1. environment
python -m venv .venv
.venv/Scripts/activate            # Windows  (source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt

# 2. reproduce the data audit (see the "97% is misleading" evidence)
python -m src.diagnostics

# 3. train + calibrate the production model
python -m src.train
python -m src.calibrate

# 4. explain, tune, monitor (optional)
python -m src.explain
python -m src.tune
python -m src.monitor

# 5. serve it
uvicorn api.main:app --reload      # then open http://127.0.0.1:8000/docs
streamlit run app/streamlit_app.py # interactive demo
```

Score an applicant via the API:
```bash
curl -X POST http://127.0.0.1:8000/score \
  -H "Content-Type: application/json" \
  -d '{"applicant":{"credit_score":560,"credit_limit_used(%)":88,"age":34},"explain_in_plain_english":true}'
```

*(Optional) plain-English notices need a local LLM:* install [Ollama](https://ollama.com) and run `ollama pull llama3.2:1b`. Without it, the system uses the deterministic notice template.

---

## Tech stack
`Python 3.13` · `scikit-learn` · `LightGBM / XGBoost` · `imbalanced-learn (SMOTE)` · `SHAP` · `Optuna` · `FastAPI` · `Streamlit` · `Ollama` · `Docker`

---

## Key takeaways (what this project demonstrates)
- **Data skepticism** — auditing a dataset before trusting a metric, and quantifying *why* a headline result is misleading.
- **Leakage-free ML engineering** — pipelines, split discipline, and cross-validation that hold up in production.
- **Right metrics for imbalanced problems** — AUC / PR-AUC / KS over accuracy.
- **Explainability & compliance** — SHAP reason codes mapped to regulator-style adverse-action notices.
- **MLOps awareness** — calibration, PSI drift monitoring, a clean serving layer, and containerisation.
- **Agentic AI** — an LLM in the loop with a guaranteed deterministic fallback.

---

## Disclaimer
The dataset is a public hackathon dataset with a near-synthetic label; the high scores reflect that, not real-world credit difficulty. This project is for **educational and portfolio purposes** and is **not** financial advice or a production credit-decisioning system.

**Dataset:** [AmExpert CodeLab 2021](https://www.kaggle.com/datasets/pradip11/amexpert-codelab-2021)
