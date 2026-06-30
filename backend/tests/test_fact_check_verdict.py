import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fact_checker import _overall_verdict
from fact_checker.schemas import ClaimSummary, ClassifierResult


def classifier(label="real", confidence=0.9):
    return ClassifierResult(
        label=label,
        confidence=confidence,
        model="test-model",
        probability_fake=1 - confidence if label == "real" else confidence,
        probability_real=confidence if label == "real" else 1 - confidence,
    )


class OverallVerdictTests(unittest.TestCase):
    def test_uncertain_when_all_claims_not_enough_info(self):
        summary = ClaimSummary(
            total_claims=3,
            supported=0,
            refuted=0,
            nei=3,
            refuted_ratio=0.0,
        )
        verdict, confidence = _overall_verdict(classifier(), summary)

        self.assertEqual(verdict, "uncertain")
        self.assertLessEqual(confidence, 0.6)

    def test_uncertain_when_classifier_confidence_is_low(self):
        summary = ClaimSummary(
            total_claims=0,
            supported=0,
            refuted=0,
            nei=0,
            refuted_ratio=0.0,
        )
        verdict, confidence = _overall_verdict(classifier(confidence=0.55), summary)

        self.assertEqual(verdict, "uncertain")
        self.assertEqual(confidence, 0.55)

    def test_refuted_claims_override_classifier(self):
        summary = ClaimSummary(
            total_claims=4,
            supported=1,
            refuted=2,
            nei=1,
            refuted_ratio=0.5,
        )
        verdict, _confidence = _overall_verdict(classifier(label="real"), summary)

        self.assertEqual(verdict, "likely_fake")


if __name__ == "__main__":
    unittest.main()
