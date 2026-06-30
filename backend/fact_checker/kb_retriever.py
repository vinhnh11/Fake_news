"""Wikipedia evidence retrieval for extracted claims."""
import html
import re
from typing import List
from urllib.parse import quote

import httpx

from fact_checker.schemas import Evidence


WIKIPEDIA_API_URL = "https://en.wikipedia.org/w/api.php"
DEFAULT_HEADERS = {
    "User-Agent": (
        "FakeNewsDetectionSystem/1.0 "
        "(https://github.com/vinhnh11/Fake_new_DL; educational demo)"
    ),
    "Accept": "application/json",
}


def _clean_snippet(text: str) -> str:
    text = html.unescape(text or "")
    text = re.sub(r"<[^>]+>", "", text)
    return " ".join(text.split())


def _wiki_url(title: str) -> str:
    return f"https://en.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}"


def retrieve_evidence(claim: str, limit: int = 3, timeout: float = 10.0) -> List[Evidence]:
    """Search Wikipedia and return short evidence snippets."""
    params = {
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrsearch": claim,
        "gsrlimit": limit,
        "prop": "extracts|info",
        "exintro": 1,
        "explaintext": 1,
        "inprop": "url",
        "redirects": 1,
    }

    with httpx.Client(timeout=timeout, headers=DEFAULT_HEADERS, follow_redirects=True) as client:
        response = client.get(WIKIPEDIA_API_URL, params=params)
        response.raise_for_status()
        data = response.json()

    pages = (data.get("query") or {}).get("pages") or {}
    evidence = []
    for page in pages.values():
        title = page.get("title") or "Wikipedia"
        extract = _clean_snippet(page.get("extract", ""))
        if not extract:
            continue
        evidence.append(
            Evidence(
                source="Wikipedia",
                title=title,
                snippet=extract[:700],
                url=page.get("fullurl") or _wiki_url(title),
            )
        )

    return evidence[:limit]
