"""
Predictor class for real-time predictions.
Loads trained model and makes predictions on new articles.
"""
import logging
import math
import pickle
from pathlib import Path
from typing import Any, Dict, Union

BACKEND_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = BACKEND_DIR / "models"
DEFAULT_MODEL_PATH = MODEL_DIR / "fake_news_model.pkl"
DEFAULT_PREPROCESSOR_PATH = MODEL_DIR / "preprocessor.pkl"
MODEL_NAME = "TF-IDF classifier"
logger = logging.getLogger(__name__)


class NewsPredictor:
    """
    Predictor for fake news detection.
    Loads trained model and preprocessor, makes predictions.
    """
    
    def __init__(self, model_path: Union[str, Path] = DEFAULT_MODEL_PATH,
                 preprocessor_path: Union[str, Path] = DEFAULT_PREPROCESSOR_PATH):
        """
        Initialize predictor with trained model.
        
        Args:
            model_path: Path to trained model
            preprocessor_path: Path to trained preprocessor
        """
        self.model_path = Path(model_path)
        self.preprocessor_path = Path(preprocessor_path)
        self.model = None
        self.model_metadata = {}
        self.input_mode = "title_text"
        self.model_name = MODEL_NAME
        self.load_model()
    
    def load_model(self) -> None:
        """Load trained model and preprocessor from disk"""
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model not found at {self.model_path}. "
                "Please train the ML model first with training/train.py"
            )
        
        if not self.preprocessor_path.exists():
            raise FileNotFoundError(
                f"Preprocessor not found at {self.preprocessor_path}. "
                "Please train the ML model first with training/train.py"
            )
        
        with open(self.model_path, "rb") as f:
            self.model = pickle.load(f)
        
        with open(self.preprocessor_path, "rb") as f:
            metadata = pickle.load(f)

        if isinstance(metadata, dict):
            self.model_metadata = metadata
            self.input_mode = metadata.get("input_mode", "title_text")
            self.model_name = metadata.get("model_name", MODEL_NAME)
        else:
            self.model_metadata = {"type": "legacy_preprocessor"}
            self.input_mode = "legacy"
            self.preprocessor = metadata
            self.model_name = "TF-IDF + Logistic Regression"
        
        logger.info("Model and preprocessor loaded successfully")

    @staticmethod
    def _combine_text(title: str, text: str, mode: str) -> str:
        if mode == "title":
            return title or ""
        if mode == "text":
            return text or ""
        return f"{title or ''} {text or ''}".strip()
    
    def predict(self, title: str, text: str) -> Dict[str, Any]:
        """
        Make prediction on article.
        
        Args:
            title: Article title
            text: Article content
            
        Returns:
            Dictionary with prediction and confidence scores
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Please initialize NewsPredictor correctly.")
        
        input_text = self._combine_text(title, text, self.input_mode)
        if self.input_mode == "legacy":
            from ml.preprocessing import clean_text
            cleaned_text = clean_text(input_text)
            features = self.preprocessor.transform([cleaned_text])
            prediction = self.model.predict(features)[0]
            probabilities = self.model.predict_proba(features)[0]
            score_type = "probability"
        else:
            prediction = self.model.predict([input_text])[0]
            if hasattr(self.model, "predict_proba"):
                probabilities = self.model.predict_proba([input_text])[0]
                score_type = "probability"
            else:
                decision = float(self.model.decision_function([input_text])[0])
                probability_fake = 1 / (1 + math.exp(-decision))
                probabilities = [1 - probability_fake, probability_fake]
                score_type = "uncalibrated_score"
        
        # Format result
        label = "fake" if prediction == 1 else "real"
        prediction_label = "Fake News" if label == "fake" else "Real News"
        probability_fake = float(probabilities[1])
        probability_real = float(probabilities[0])
        confidence = max(probability_fake, probability_real)

        result = {
            "prediction": prediction_label,
            "label": label,
            "confidence": confidence,
            "confidence_percent": round(confidence * 100, 2),
            "probability_fake": probability_fake,
            "probability_real": probability_real,
            "score_type": score_type,
            "model": self.model_name
        }

        if score_type == "uncalibrated_score":
            result["warning"] = (
                "LinearSVC does not provide calibrated probabilities; "
                "fake/real values are normalized decision scores."
            )

        return result

