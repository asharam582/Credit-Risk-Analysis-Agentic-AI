"""Agentic layer: turn SHAP reason codes into a plain-English adverse-action notice.

When a lender declines an applicant, US regulation (ECOA / FCRA) requires an
"adverse action notice" stating the principal reasons in language a person can
understand. Our model already produces signed SHAP reason codes; this module
uses a LOCAL large language model (via Ollama) to narrate them into a compliant,
human-readable explanation.

Why local (Ollama) instead of a cloud API:
  - No API key, no per-call cost, fully offline — the applicant's financial data
    never leaves the machine, which is exactly what you want for sensitive PII.
  - Demonstrates the 2026-relevant skill of running open-weight LLMs locally.

If Ollama isn't running, we fall back to a deterministic template so the pipeline
never hard-fails — a real system needs a guaranteed notice even when the LLM is
unavailable.
"""
import os

import httpx

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:1b")

# Kept deliberately simple and directive so a small (~1B) local model can follow
# it reliably. The task is framed as "rewrite these facts into a paragraph",
# which small models handle well, rather than open-ended compliance reasoning.
SYSTEM_PROMPT = (
    "You are a bank's customer-letter writer. Rewrite the facts the user gives you "
    "into one short, polite paragraph (4-5 sentences) telling the applicant the "
    "decision and the main factors. Use only the facts provided. Plain, warm, "
    "professional tone. Do not add new numbers or reasons. Do not give advice."
)


def _build_user_prompt(result: dict) -> str:
    decision = result["decision"]
    prob = result["probability_of_default"]
    drivers = [
        f"- {c['feature']} ({'raised' if c['direction'] == 'increases_risk' else 'lowered'} the risk)"
        for c in result.get("reason_codes", [])
    ]
    return (
        f"Decision: {decision.upper()}.\n"
        f"Estimated probability of default: {prob:.0%}.\n"
        f"The main factors, most important first:\n" + "\n".join(drivers) + "\n\n"
        f"Write the letter now:"
    )


# Small local models sometimes over-refuse on financial wording. If the reply
# looks like a refusal, we discard it and use the deterministic template so the
# system ALWAYS returns a usable notice.
_REFUSAL_MARKERS = ("i cannot", "i can't", "i'm not able", "i am not able",
                    "cannot write", "unable to")


def _looks_like_refusal(text: str) -> bool:
    low = text.lower()
    return any(m in low for m in _REFUSAL_MARKERS)


def _fallback(result: dict) -> str:
    """Deterministic notice used when the LLM is unavailable."""
    verb = "declined" if result["decision"] == "decline" else "approved"
    top = ", ".join(c["feature"] for c in result.get("reason_codes", [])[:3])
    return (
        f"Thank you for your application. After review, your application was {verb}. "
        f"The main factors in this decision were: {top}. "
        "You have the right to a free copy of any credit report used and to "
        "dispute inaccurate information. This notice is provided for educational "
        "purposes and is not financial advice."
    )


def explain_decision(result: dict, model: str = OLLAMA_MODEL) -> str:
    """Generate a plain-English adverse-action notice from a scoring result."""
    try:
        resp = httpx.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": _build_user_prompt(result)},
                ],
                "stream": False,
                "think": False,
                "options": {"temperature": 0.2},
            },
            timeout=120,
        )
        resp.raise_for_status()
        text = resp.json()["message"]["content"].strip()
        if not text or _looks_like_refusal(text):
            return _fallback(result)
        return text
    except Exception as e:  # Ollama not running, model missing, etc.
        return _fallback(result) + f"\n\n[note: local LLM unavailable ({type(e).__name__}); template used]"


if __name__ == "__main__":
    from src.inference import score_applicant

    example = {
        "gender": "M", "occupation_type": "Laborers", "age": 34,
        "net_yearly_income": 90000, "credit_limit": 25000,
        "credit_limit_used(%)": 88, "credit_score": 560,
        "prev_defaults": 0, "default_in_last_6months": 0,
    }
    result = score_applicant(example)
    print("SCORING:", result["decision"], result["probability_of_default"])
    print("\nNOTICE:\n" + explain_decision(result))
