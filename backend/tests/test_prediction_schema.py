import sys
import unittest
from pathlib import Path

from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from schemas.prediction import PredictionRequest, PredictionResponse


class PredictionSchemaTests(unittest.TestCase):
    def test_request_requires_url_or_title_and_text(self):
        with self.assertRaises(ValidationError):
            PredictionRequest(title="Only title")

    def test_request_accepts_manual_text(self):
        request = PredictionRequest(title="Title", text="Body")

        self.assertEqual(request.title, "Title")
        self.assertEqual(request.text, "Body")

    def test_response_accepts_uncalibrated_score_metadata(self):
        response = PredictionResponse(
            prediction="Fake News",
            label="fake",
            confidence=0.9,
            confidence_percent=90.0,
            probability_fake=0.9,
            probability_real=0.1,
            score_type="uncalibrated_score",
            model="TF-IDF + LinearSVC",
            warning="Not calibrated.",
        )

        self.assertEqual(response.score_type, "uncalibrated_score")
        self.assertEqual(response.warning, "Not calibrated.")


if __name__ == "__main__":
    unittest.main()
