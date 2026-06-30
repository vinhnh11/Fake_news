"""Claim extraction prompts for Gemini."""
from typing import List, Optional

from fact_checker.client import GeminiClient


MAX_ARTICLE_CHARS = 20000


def _normalize_claims(items, max_claims: int) -> List[str]:
    claims = []
    seen = set()
    if not isinstance(items, list):
        return claims

    for item in items:
        if not isinstance(item, str):
            continue
        claim = " ".join(item.split())
        if not claim or len(claim) < 12:
            continue
        key = claim.lower()
        if key in seen:
            continue
        seen.add(key)
        claims.append(claim)
        if len(claims) >= max_claims:
            break
    return claims


def build_claim_extraction_prompt(title: str, text: str) -> str:
    clipped_text = (text or "")[:MAX_ARTICLE_CHARS]
    return f"""You are a fact-checking assistant. Extract factual claims from this news article.
Return ONLY a JSON array of strings, each string is one atomic factual claim.
Each claim must be verifiable (not opinion, not prediction).
Only include claims that can be checked against Wikipedia or public knowledge.

Article title: {title or "Untitled"}
Article text: {clipped_text}

Respond ONLY with a valid JSON array:
["claim 1", "claim 2", ...]"""


def extract_claims(
    title: str,
    text: str,
    client: Optional[GeminiClient] = None,
    max_claims: int = 8,
) -> List[str]:
    gemini = client or GeminiClient()
    prompt = build_claim_extraction_prompt(title, text)
    data = gemini.generate_json(prompt)
    return _normalize_claims(data, max_claims=max_claims)
