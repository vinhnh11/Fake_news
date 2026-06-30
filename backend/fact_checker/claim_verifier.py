"""Claim verification prompts for Gemini."""
from typing import List, Optional

from fact_checker.client import GeminiClient
from fact_checker.schemas import Evidence


VALID_VERDICTS = {"SUPPORTED", "REFUTED", "NOT_ENOUGH_INFO"}


def format_evidence(evidence: List[Evidence]) -> str:
    if not evidence:
        return "No relevant Wikipedia evidence was found."
    return "\n\n".join(
        f"Source {index}: {item.title}\nURL: {item.url}\nExcerpt: {item.snippet}"
        for index, item in enumerate(evidence, start=1)
    )


def build_verification_prompt(claim: str, evidence_text: str) -> str:
    return f"""You are a fact-checker. Determine if this claim is SUPPORTED, REFUTED, or NOT_ENOUGH_INFO
based on the provided evidence.

Claim: {claim}
Evidence from Wikipedia: {evidence_text}

Respond in JSON only:
{{"verdict": "SUPPORTED"|"REFUTED"|"NOT_ENOUGH_INFO", "confidence": 0.0-1.0, "reasoning": "..."}}"""


def _coerce_confidence(value) -> float:
    try:
        return min(max(float(value), 0.0), 1.0)
    except (TypeError, ValueError):
        return 0.0


def verify_claim(
    claim: str,
    evidence: List[Evidence],
    client: Optional[GeminiClient] = None,
) -> dict:
    if not evidence:
        return {
            "verdict": "NOT_ENOUGH_INFO",
            "confidence": 0.0,
            "reasoning": "No relevant Wikipedia evidence was found.",
        }

    gemini = client or GeminiClient()
    data = gemini.generate_json(build_verification_prompt(claim, format_evidence(evidence)))
    if not isinstance(data, dict):
        data = {}

    verdict = str(data.get("verdict", "NOT_ENOUGH_INFO")).strip().upper()
    if verdict in {"NEI", "NOT ENOUGH INFO", "NOT_ENOUGH"}:
        verdict = "NOT_ENOUGH_INFO"
    if verdict not in VALID_VERDICTS:
        verdict = "NOT_ENOUGH_INFO"

    return {
        "verdict": verdict,
        "confidence": _coerce_confidence(data.get("confidence")),
        "reasoning": str(data.get("reasoning") or "").strip() or None,
    }
