"""Pydantic schemas for the Gemini fact-checking pipeline."""
from typing import List, Literal, Optional

from pydantic import BaseModel, Field, HttpUrl, model_validator


Verdict = Literal["SUPPORTED", "REFUTED", "NOT_ENOUGH_INFO"]
OverallVerdict = Literal["likely_real", "likely_fake", "uncertain"]


class CheckRequest(BaseModel):
    """Request payload for fact checking by text or URL."""

    url: Optional[HttpUrl] = Field(None, description="Public article URL")
    title: Optional[str] = Field(None, description="Article title")
    text: Optional[str] = Field(None, description="Article body text")

    @model_validator(mode="after")
    def validate_source(self):
        if self.url:
            return self
        if self.title and self.text:
            return self
        raise ValueError("Provide either url or both title and text.")


class Evidence(BaseModel):
    source: str = "Wikipedia"
    title: str
    snippet: str
    url: str


class ClassifierResult(BaseModel):
    label: Literal["fake", "real"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    model: str
    probability_fake: Optional[float] = Field(None, ge=0.0, le=1.0)
    probability_real: Optional[float] = Field(None, ge=0.0, le=1.0)
    score_type: Literal["probability", "uncalibrated_score"] = "probability"
    warning: Optional[str] = None


class Claim(BaseModel):
    claim_text: str
    verdict: Verdict
    confidence: float = Field(..., ge=0.0, le=1.0)
    reasoning: Optional[str] = None
    evidence: List[Evidence] = Field(default_factory=list)


class ClaimSummary(BaseModel):
    total_claims: int
    supported: int
    refuted: int
    nei: int
    refuted_ratio: float


class CheckReport(BaseModel):
    overall_verdict: OverallVerdict
    overall_confidence: float = Field(..., ge=0.0, le=1.0)
    classifier: ClassifierResult
    claims: List[Claim] = Field(default_factory=list)
    summary: ClaimSummary
    warnings: List[str] = Field(default_factory=list)
    title: Optional[str] = None
    url: Optional[str] = None
