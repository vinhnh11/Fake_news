"""
FastAPI application for fake news detection.
Entry point for the backend server.
"""
import logging
import os
import time
from collections import defaultdict, deque
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from starlette.responses import JSONResponse

from api.routes import router as api_router
from fact_checker.client import DEFAULT_GEMINI_MODEL


BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent
load_dotenv(PROJECT_ROOT / ".env")
load_dotenv(BACKEND_DIR / ".env", override=True)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _parse_csv_env(name: str, default: str) -> list[str]:
    raw_value = os.getenv(name, default)
    return [item.strip() for item in raw_value.split(",") if item.strip()]


def _rate_limit_config() -> tuple[int, int]:
    max_requests = int(os.getenv("RATE_LIMIT_REQUESTS", "120"))
    window_seconds = int(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "60"))
    return max_requests, window_seconds


def _cors_config() -> tuple[list[str], bool]:
    origins = _parse_csv_env("CORS_ALLOW_ORIGINS", "http://localhost:5173")
    allow_credentials = os.getenv("CORS_ALLOW_CREDENTIALS", "false").lower() == "true"
    if "*" in origins and allow_credentials:
        logger.warning("CORS_ALLOW_CREDENTIALS=true is ignored when CORS_ALLOW_ORIGINS contains *")
        allow_credentials = False
    return origins, allow_credentials


cors_origins, cors_allow_credentials = _cors_config()

app = FastAPI(
    title="Fake News Detection API",
    description="API for detecting fake news using ML models and Gemini fact checking",
    version="0.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=cors_allow_credentials,
    allow_methods=["*"],
    allow_headers=["*"],
)

_request_log = defaultdict(deque)


@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    """Small in-memory rate limit for the MVP API."""
    if request.url.path in {"/health", "/docs", "/openapi.json"}:
        return await call_next(request)

    max_requests, window_seconds = _rate_limit_config()
    if max_requests <= 0:
        return await call_next(request)

    client_host = request.client.host if request.client else "unknown"
    now = time.monotonic()
    history = _request_log[client_host]

    while history and now - history[0] > window_seconds:
        history.popleft()

    if len(history) >= max_requests:
        return JSONResponse(
            status_code=429,
            content={"detail": "Rate limit exceeded. Please try again later."},
        )

    history.append(now)
    return await call_next(request)

app.include_router(api_router, prefix="/api/v1", tags=["predictions"])


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}


@app.on_event("startup")
async def startup_event():
    """Log startup information."""
    crawl4ai_url = os.getenv("CRAWL4AI_BASE_URL", "http://localhost:11235")
    gemini_model = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
    gemini_configured = bool(os.getenv("GEMINI_API_KEY"))
    logger.info("Fake News Detection API starting...")
    logger.info(f"Crawl4AI Service: {crawl4ai_url}")
    logger.info(f"Gemini model: {gemini_model}")
    logger.info(f"Gemini API key configured: {gemini_configured}")
    logger.info("API Documentation: http://localhost:8000/docs")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
