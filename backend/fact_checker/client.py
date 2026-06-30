"""Gemini API wrapper with retry, JSON parsing, and clear configuration errors."""
import json
import os
import re
import time
from typing import Any, Optional


DEFAULT_GEMINI_MODEL = "gemini-2.0-flash"


class GeminiConfigError(RuntimeError):
    """Raised when the Gemini client cannot be configured."""


class GeminiResponseError(RuntimeError):
    """Raised when Gemini returns an unusable response."""


class GeminiClient:
    """Thin wrapper around the google-genai client."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        max_retries: int = 2,
        retry_delay: float = 1.0,
    ):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.model = model or os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self._client = None
        self._legacy_model = None
        self._backend = None

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    def _get_client(self):
        if not self.api_key:
            raise GeminiConfigError("GEMINI_API_KEY is not set.")

        if self._client is not None or self._legacy_model is not None:
            return self._client or self._legacy_model

        try:
            from google import genai

            self._client = genai.Client(api_key=self.api_key)
            self._backend = "google-genai"
            return self._client
        except ImportError:
            pass

        try:
            import google.generativeai as legacy_genai

            legacy_genai.configure(api_key=self.api_key)
            self._legacy_model = legacy_genai.GenerativeModel(self.model)
            self._backend = "google-generativeai"
            return self._legacy_model
        except ImportError as exc:
            raise GeminiConfigError(
                "Install google-genai to use Gemini: pip install google-genai"
            ) from exc

    def generate_text(self, prompt: str) -> str:
        """Generate raw text from Gemini."""
        last_error = None
        for attempt in range(self.max_retries + 1):
            try:
                client = self._get_client()
                if self._backend == "google-genai":
                    response = client.models.generate_content(
                        model=self.model,
                        contents=prompt,
                    )
                else:
                    response = client.generate_content(prompt)

                text = self._extract_text(response)
                if not text:
                    raise GeminiResponseError("Gemini returned an empty response.")
                return text.strip()
            except Exception as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    break
                time.sleep(self.retry_delay * (2**attempt))

        raise GeminiResponseError(f"Gemini request failed: {last_error}") from last_error

    def generate_json(self, prompt: str) -> Any:
        """Generate and parse a JSON object or array from Gemini."""
        text = self.generate_text(prompt)
        return self._parse_json(text)

    def test_connection(self):
        """Return a small status dict for CLI smoke tests."""
        try:
            text = self.generate_text("Reply with the single word: ok")
            return {
                "ok": True,
                "model": self.model,
                "backend": self._backend,
                "response": text[:80],
            }
        except Exception as exc:
            return {
                "ok": False,
                "model": self.model,
                "error": str(exc),
            }

    @staticmethod
    def _extract_text(response) -> str:
        text = getattr(response, "text", None)
        if text:
            return text

        candidates = getattr(response, "candidates", None) or []
        chunks = []
        for candidate in candidates:
            content = getattr(candidate, "content", None)
            parts = getattr(content, "parts", None) or []
            for part in parts:
                part_text = getattr(part, "text", None)
                if part_text:
                    chunks.append(part_text)
        return "\n".join(chunks)

    @staticmethod
    def _parse_json(text: str) -> Any:
        cleaned = text.strip()
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            pass

        array_start = cleaned.find("[")
        array_end = cleaned.rfind("]")
        object_start = cleaned.find("{")
        object_end = cleaned.rfind("}")

        candidates = []
        if array_start != -1 and array_end > array_start:
            candidates.append(cleaned[array_start : array_end + 1])
        if object_start != -1 and object_end > object_start:
            candidates.append(cleaned[object_start : object_end + 1])

        for candidate in candidates:
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                continue

        raise GeminiResponseError(f"Gemini did not return valid JSON: {text[:300]}")
