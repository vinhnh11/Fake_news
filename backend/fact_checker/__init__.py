"""Fact-checking pipeline backed by Gemini and Wikipedia evidence."""
from threading import Lock
from typing import List, Optional

from fact_checker.claim_extractor import extract_claims
from fact_checker.claim_verifier import verify_claim
from fact_checker.client import GeminiClient
from fact_checker.kb_retriever import retrieve_evidence
from fact_checker.schemas import (
    CheckReport,
    Claim,
    ClaimSummary,
    ClassifierResult,
)
from ml.predictor import NewsPredictor


_predictor = None
_predictor_lock = Lock()


def get_classifier_predictor() -> NewsPredictor:
    """Load the ML classifier lazily."""
    global _predictor
    if _predictor is None:
        with _predictor_lock:
            if _predictor is None:
                _predictor = NewsPredictor()
    return _predictor


def _classifier_result(title: str, text: str) -> ClassifierResult:
    prediction = get_classifier_predictor().predict(title, text)
    return ClassifierResult(
        label=prediction["label"],
        confidence=float(prediction["confidence"]),
        probability_fake=prediction.get("probability_fake"),
        probability_real=prediction.get("probability_real"),
        model=prediction["model"],
        score_type=prediction.get("score_type", "probability"),
        warning=prediction.get("warning"),
    )


def _summarize_claims(claims: List[Claim]) -> ClaimSummary:
    total = len(claims)
    supported = sum(1 for claim in claims if claim.verdict == "SUPPORTED")
    refuted = sum(1 for claim in claims if claim.verdict == "REFUTED")
    nei = sum(1 for claim in claims if claim.verdict == "NOT_ENOUGH_INFO")
    return ClaimSummary(
        total_claims=total,
        supported=supported,
        refuted=refuted,
        nei=nei,
        refuted_ratio=(refuted / total) if total else 0.0,
    )


def _overall_verdict(classifier: ClassifierResult, summary: ClaimSummary):
    if summary.total_claims:
        supported_ratio = summary.supported / summary.total_claims
        if summary.supported == 0 and summary.refuted == 0:
            return "uncertain", min(0.6, max(0.35, classifier.confidence * 0.5))
        if summary.supported and summary.refuted:
            refuted_ratio = summary.refuted / summary.total_claims
            if abs(supported_ratio - refuted_ratio) < 0.2:
                return "uncertain", max(0.45, min(0.7, classifier.confidence * 0.65))
        if summary.refuted_ratio >= 0.35:
            confidence = min(0.98, 0.65 + summary.refuted_ratio * 0.3)
            return "likely_fake", max(confidence, classifier.confidence * 0.75)
        if summary.refuted == 0 and supported_ratio >= 0.6:
            confidence = min(0.96, 0.62 + supported_ratio * 0.25)
            return "likely_real", max(confidence, classifier.confidence * 0.7)

    if classifier.confidence < 0.6:
        return "uncertain", classifier.confidence

    verdict = "likely_fake" if classifier.label == "fake" else "likely_real"
    return verdict, classifier.confidence


def check_article(
    title: str,
    text: str,
    client: Optional[GeminiClient] = None,
    max_claims: int = 8,
    url: Optional[str] = None,
) -> CheckReport:
    """Run classifier, claim extraction, evidence retrieval, and verification."""
    if not text or not text.strip():
        raise ValueError("Article text is required.")

    warnings = []
    title = title or "Untitled"
    classifier = _classifier_result(title, text)
    gemini = client or GeminiClient()

    verified_claims: List[Claim] = []
    if not gemini.is_configured:
        warnings.append("GEMINI_API_KEY is not set; claim checking was skipped.")
    else:
        try:
            claim_texts = extract_claims(title, text, client=gemini, max_claims=max_claims)
        except Exception as exc:
            warnings.append(f"Claim extraction failed; classifier-only result returned. {exc}")
            claim_texts = []

        for claim_text in claim_texts:
            try:
                evidence = retrieve_evidence(claim_text)
            except Exception as exc:
                warnings.append(f"Wikipedia retrieval failed for one claim. {exc}")
                evidence = []

            try:
                verification = verify_claim(claim_text, evidence, client=gemini)
            except Exception as exc:
                warnings.append(f"Gemini verification failed for one claim. {exc}")
                verification = {
                    "verdict": "NOT_ENOUGH_INFO",
                    "confidence": 0.0,
                    "reasoning": "Verification failed.",
                }

            verified_claims.append(
                Claim(
                    claim_text=claim_text,
                    verdict=verification["verdict"],
                    confidence=verification["confidence"],
                    reasoning=verification.get("reasoning"),
                    evidence=evidence,
                )
            )

    summary = _summarize_claims(verified_claims)
    overall_verdict, overall_confidence = _overall_verdict(classifier, summary)

    return CheckReport(
        overall_verdict=overall_verdict,
        overall_confidence=overall_confidence,
        classifier=classifier,
        claims=verified_claims,
        summary=summary,
        warnings=warnings,
        title=title,
        url=url,
    )


__all__ = [
    "CheckReport",
    "Claim",
    "ClaimSummary",
    "ClassifierResult",
    "GeminiClient",
    "check_article",
    "extract_claims",
    "retrieve_evidence",
    "verify_claim",
]
