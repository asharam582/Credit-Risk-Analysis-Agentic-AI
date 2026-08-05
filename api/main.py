"""FastAPI credit-scoring service.

POST /score with an applicant -> calibrated probability of default, an
approve/decline decision, and SHAP reason codes. Optionally set
`explain_in_plain_english=true` to have the Phase 4 LLM agent narrate the reasons
as a compliant adverse-action notice.

Run:  uvicorn api.main:app --reload
Docs: http://127.0.0.1:8000/docs  (interactive Swagger UI, free with FastAPI)
"""
from typing import Optional

from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.inference import score_applicant

app = FastAPI(
    title="Credit Risk Scoring API",
    description="Leakage-free credit default scoring with explainable reason codes.",
    version="1.0.0",
)


class Applicant(BaseModel):
    """All fields optional: the pipeline imputes anything missing."""
    gender: Optional[str] = None
    owns_car: Optional[str] = None
    owns_house: Optional[str] = None
    occupation_type: Optional[str] = None
    age: Optional[float] = None
    no_of_children: Optional[float] = None
    net_yearly_income: Optional[float] = None
    no_of_days_employed: Optional[float] = None
    total_family_members: Optional[float] = None
    migrant_worker: Optional[float] = None
    yearly_debt_payments: Optional[float] = None
    credit_limit: Optional[float] = None
    credit_limit_used_pct: Optional[float] = Field(None, alias="credit_limit_used(%)")
    credit_score: Optional[float] = None
    prev_defaults: Optional[float] = None
    default_in_last_6months: Optional[float] = None

    model_config = {"populate_by_name": True}


class ScoreRequest(BaseModel):
    applicant: Applicant
    threshold: float = 0.5
    explain_in_plain_english: bool = False


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/score")
def score(req: ScoreRequest):
    # by_alias so 'credit_limit_used(%)' maps back to the model's column name
    payload = req.applicant.model_dump(by_alias=True, exclude_none=True)
    result = score_applicant(payload, threshold=req.threshold)

    if req.explain_in_plain_english:
        from agent.adverse_action import explain_decision
        result["adverse_action_notice"] = explain_decision(result)

    return result
