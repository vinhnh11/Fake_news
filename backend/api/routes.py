"""
API routes for prediction endpoints.
Handles both URL-based and manual text-based predictions.
"""
import json
from pathlib import Path
from threading import Lock

from fastapi import APIRouter, HTTPException
from starlette.concurrency import run_in_threadpool

from crawler.article_crawler import crawl_article_async, Crawl4AIError
from fact_checker import check_article
from fact_checker.schemas import CheckReport, CheckRequest
from ml.predictor import NewsPredictor, DEFAULT_MODEL_PATH, DEFAULT_PREPROCESSOR_PATH, MODEL_NAME
from schemas.prediction import PredictionRequest, PredictionResponse

router = APIRouter()

_predictor = None
_predictor_lock = Lock()


def get_predictor() -> NewsPredictor:
    """Load the predictor lazily so the API can start before training."""
    global _predictor
    if _predictor is None:
        with _predictor_lock:
            if _predictor is None:
                try:
                    _predictor = NewsPredictor()
                except FileNotFoundError as exc:
                    raise HTTPException(status_code=503, detail=str(exc))
    return _predictor


@router.post("/predict", response_model=PredictionResponse, response_model_exclude_none=True)
async def predict_news(request: PredictionRequest):
    """
    Predict if a news article is fake or real.
    
    Accepts either:
    - URL of the article
    - Title and text manually provided
    
    Args:
        request: PredictionRequest containing either URL or (title, text)
        
    Returns:
        PredictionResponse with prediction result and confidence
    """
    if request.url:
        return await predict_from_url(request.url)

    predictor = get_predictor()
    return predictor.predict(request.title, request.text)


async def predict_from_url(url: str):
    try:
        article_data = await crawl_article_async(url)
    except Crawl4AIError as e:
        raise HTTPException(status_code=400, detail=str(e))

    predictor = get_predictor()
    result = predictor.predict(article_data["title"], article_data["text"])
    return {
        **result,
        "url": article_data["url"],
        "title": article_data["title"],
        "word_count": article_data["word_count"],
        "text_preview": article_data["text_preview"]
    }


@router.post("/check", response_model=CheckReport, response_model_exclude_none=True)
async def check_news(request: CheckRequest):
    """
    Run classifier + Gemini claim verification on article text or a URL.

    If Gemini is not configured, the endpoint still returns the classifier
    verdict and includes a warning that claim checking was skipped.
    """
    if request.url:
        try:
            article_data = await crawl_article_async(str(request.url))
        except Crawl4AIError as e:
            raise HTTPException(status_code=400, detail=str(e))

        title = article_data["title"]
        text = article_data["text"]
        source_url = article_data["url"]
    else:
        title = request.title or "Untitled"
        text = request.text or ""
        source_url = None

    try:
        return await run_in_threadpool(
            check_article,
            title=title,
            text=text,
            url=source_url,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@router.get("/model-info")
async def get_model_info():
    """Get information about the current model"""
    backend_dir = Path(__file__).resolve().parents[1]
    project_root = backend_dir.parent
    metrics_path = backend_dir / "models" / "metrics.json"
    dataset_path = project_root / "data" / "fake_news_dataset.csv"
    if not DEFAULT_MODEL_PATH.exists() or not DEFAULT_PREPROCESSOR_PATH.exists():
        return {
            "status": "not_trained",
            "model": MODEL_NAME,
            "message": "Model is not yet trained. Run python training/train.py --output-dir backend/models from the project root."
        }

    if metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as f:
            metrics = json.load(f)
    else:
        metrics = {}

    dataset_size = metrics.get("dataset_size")
    if dataset_size is None and dataset_path.exists():
        with open(dataset_path, "r", encoding="utf-8") as f:
            dataset_size = max(sum(1 for _ in f) - 1, 0)

    train_size = metrics.get("train_size")
    test_size = metrics.get("test_size")
    if dataset_size is not None and (train_size is None or test_size is None):
        test_size = int(dataset_size * 0.2)
        train_size = dataset_size - test_size

    return {
        "status": "ready",
        "model": metrics.get("model_name", MODEL_NAME),
        "model_path": str(DEFAULT_MODEL_PATH),
        "preprocessor_path": str(DEFAULT_PREPROCESSOR_PATH),
        "dataset_size": dataset_size,
        "train_size": train_size,
        "test_size": test_size,
        "metrics": metrics
    }
