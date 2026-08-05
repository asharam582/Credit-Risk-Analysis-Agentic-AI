"""Streamlit demo: enter an applicant, get a calibrated risk decision + reasons.

This is the human-facing face of the whole project: it calls the shared
inference module for a calibrated probability and SHAP reason codes, then asks
the local LLM agent to narrate a plain-English adverse-action notice.

Run:  streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

# make `src` / `agent` importable when run via `streamlit run`
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from agent.adverse_action import explain_decision
from src.inference import score_applicant

st.set_page_config(page_title="Credit Risk Scorer", page_icon="💳")
st.title("💳 Credit Risk Scorer")
st.caption("Leakage-free model · calibrated probability · SHAP reason codes · "
           "local-LLM adverse-action notice")

with st.sidebar:
    st.header("Applicant")
    credit_score = st.slider("Credit score", 300, 900, 650)
    credit_util = st.slider("Credit limit used (%)", 0, 150, 55)
    income = st.number_input("Net yearly income", 10000, 1_000_000, 120000, step=5000)
    credit_limit = st.number_input("Credit limit", 1000, 500_000, 30000, step=1000)
    age = st.slider("Age", 18, 90, 40)
    prev_defaults = st.selectbox("Previous defaults", [0, 1, 2], index=0)
    default_6m = st.selectbox("Default in last 6 months", [0, 1], index=0)
    occupation = st.selectbox(
        "Occupation", ["Laborers", "Core staff", "Sales staff", "Managers", "Unknown"]
    )
    threshold = st.slider("Decision threshold", 0.05, 0.95, 0.50, 0.05)

applicant = {
    "credit_score": credit_score, "credit_limit_used(%)": credit_util,
    "net_yearly_income": income, "credit_limit": credit_limit, "age": age,
    "prev_defaults": prev_defaults, "default_in_last_6months": default_6m,
    "occupation_type": occupation,
}

if st.button("Score applicant", type="primary"):
    result = score_applicant(applicant, threshold=threshold)
    prob = result["probability_of_default"]

    col1, col2 = st.columns(2)
    col1.metric("Probability of default", f"{prob:.1%}")
    decision = result["decision"]
    col2.metric("Decision", "❌ Decline" if decision == "decline" else "✅ Approve")

    st.progress(min(prob, 1.0))

    st.subheader("Why — top reason codes")
    for c in result["reason_codes"]:
        arrow = "🔴 ↑ risk" if c["direction"] == "increases_risk" else "🟢 ↓ risk"
        st.write(f"{arrow} — **{c['feature']}**")

    st.subheader("Adverse-action notice (local LLM)")
    with st.spinner("Generating notice via local model…"):
        st.info(explain_decision(result))
