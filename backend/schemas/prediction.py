"""
Pydantic schemas for prediction requests and responses.
"""
from typing import Literal, Optional

from pydantic import BaseModel, Field
from pydantic import model_validator


class PredictionRequest(BaseModel):
    """Request schema for predictions"""

    url: Optional[str] = Field(None, description="URL of the news article")
    title: Optional[str] = Field(None, description="Title of the article")
    text: Optional[str] = Field(None, description="Content text of the article")

    @model_validator(mode="after")
    def validate_source(self):
        if self.url:
            return self
        if self.title and self.text:
            return self
        raise ValueError("Provide either url or both title and text.")

    class Config:
        json_schema_extra = {
            "example": {
                "title": "Breaking News",
                "text": "This is the article content..."
            }
        }


class PredictionResponse(BaseModel):
    """Response schema for predictions"""

    prediction: str = Field(..., description="Human readable prediction")
    label: Literal["fake", "real"] = Field(..., description="Prediction label")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score")
    confidence_percent: float = Field(..., ge=0.0, le=100.0)
    probability_fake: Optional[float] = Field(None, ge=0.0, le=1.0)
    probability_real: Optional[float] = Field(None, ge=0.0, le=1.0)
    score_type: Literal["probability", "uncalibrated_score"] = "probability"
    model: str = Field(..., description="Model name")
    warning: Optional[str] = None
    url: Optional[str] = None
    title: Optional[str] = None
    word_count: Optional[int] = Field(None, ge=0)
    text_preview: Optional[str] = None

    class Config:
        json_schema_extra = {
            "example": {
                "prediction": "Fake News",
                "label": "fake",
                "confidence": 0.92,
                "confidence_percent": 92.0,
                "probability_fake": 0.92,
                "probability_real": 0.08,
                "score_type": "probability",
                "model": "TF-IDF + Logistic Regression"
            }
        }
