"""
Web crawler that integrates with Crawl4AI Docker service.
Crawl4AI runs as a separate Docker container and handles content extraction via API.
"""
import asyncio
import ipaddress
import logging
import os
import re
import socket
from typing import Dict
from urllib.parse import urlparse

import httpx

logger = logging.getLogger(__name__)

DEFAULT_CRAWL4AI_BASE_URL = "http://localhost:11235"
CRAWL4AI_TIMEOUT = 30
MIN_WORD_COUNT = 50
LOCAL_HOSTNAMES = {"localhost", "localhost.localdomain"}


class Crawl4AIError(Exception):
    """Custom exception for Crawl4AI related errors"""
    pass


def _is_disallowed_ip(ip_address: ipaddress._BaseAddress) -> bool:
    return (
        ip_address.is_private
        or ip_address.is_loopback
        or ip_address.is_link_local
        or ip_address.is_multicast
        or ip_address.is_unspecified
    )


async def _resolve_hostname_addresses(hostname: str) -> set[ipaddress._BaseAddress]:
    loop = asyncio.get_running_loop()
    try:
        addr_infos = await loop.getaddrinfo(
            hostname,
            None,
            type=socket.SOCK_STREAM,
        )
    except socket.gaierror as exc:
        raise ValueError(f"Could not resolve host: {hostname}") from exc

    addresses = set()
    for family, _, _, _, sockaddr in addr_infos:
        if family not in {socket.AF_INET, socket.AF_INET6}:
            continue
        addresses.add(ipaddress.ip_address(sockaddr[0]))
    return addresses


async def validate_url(url: str) -> bool:
    """
    Validate URL is safe to crawl.
    
    Args:
        url: URL to validate
        
    Returns:
        True if valid, False otherwise
        
    Raises:
        ValueError: If URL is invalid (localhost, private IP, file://, etc.)
    """
    try:
        parsed = urlparse(url)
        
        # Check scheme
        if parsed.scheme not in ('http', 'https'):
            raise ValueError(f"Invalid URL scheme: {parsed.scheme}. Only HTTP(S) allowed.")
        
        hostname = parsed.hostname
        if not hostname:
            raise ValueError("URL must include a host.")

        hostname = hostname.rstrip(".").lower()
        if hostname in LOCAL_HOSTNAMES:
            raise ValueError("localhost URLs are not allowed")

        try:
            ip_address = ipaddress.ip_address(hostname)
        except ValueError:
            ip_address = None

        if ip_address and _is_disallowed_ip(ip_address):
            raise ValueError(f"Private or local IP addresses are not allowed: {hostname}")

        if not ip_address:
            resolved_addresses = await _resolve_hostname_addresses(hostname)
            blocked = [str(address) for address in resolved_addresses if _is_disallowed_ip(address)]
            if blocked:
                raise ValueError(
                    "Host resolves to private or local IP addresses: "
                    f"{', '.join(sorted(blocked))}"
                )
        
        return True
    
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"Invalid URL: {str(e)}")


async def crawl_article_async(url: str) -> Dict:
    """
    Crawl article content from URL using Crawl4AI Docker service.
    
    Args:
        url: Article URL to crawl
        
    Returns:
        Dict with extracted article content:
        {
            "url": "...",
            "title": "...",
            "text": "...",
            "markdown": "...",
            "word_count": 123,
            "text_preview": "..."
        }
        
    Raises:
        Crawl4AIError: If crawling fails or content extraction is insufficient
    """
    # Validate URL
    try:
        await validate_url(url)
    except ValueError as e:
        raise Crawl4AIError(f"Invalid URL: {str(e)}")
    
    try:
        async with httpx.AsyncClient(timeout=CRAWL4AI_TIMEOUT) as client:
            crawl4ai_base_url = os.getenv(
                "CRAWL4AI_BASE_URL",
                DEFAULT_CRAWL4AI_BASE_URL,
            ).rstrip("/")

            # Call Crawl4AI API endpoint
            payload = {
                "format": "markdown",
                "screenshot": False,
                "cache_mode": "BYPASS"
            }
            
            logger.info(f"Crawling URL with Crawl4AI: {url}")
            response = await client.post(
                f"{crawl4ai_base_url}/crawl",
                json={"urls": [url], **payload}
            )
            response.raise_for_status()
            
            result = response.json()
            if "results" in result:
                results = result.get("results") or []
                if not results:
                    raise Crawl4AIError("Crawl4AI returned no crawl results")
                result = results[0]
                if not result.get("success", True):
                    error_message = result.get("error_message") or "Crawl4AI crawl failed"
                    raise Crawl4AIError(error_message)
            
            # Extract markdown content
            markdown = result.get("markdown", "")
            if isinstance(markdown, dict):
                markdown = (
                    markdown.get("raw_markdown")
                    or markdown.get("markdown_with_citations")
                    or markdown.get("fit_markdown")
                    or ""
                )
            text = result.get("extracted_content") or result.get("text") or _markdown_to_text(markdown)
            
            # Extract metadata
            metadata = result.get("metadata", {})
            title = metadata.get("title") or _extract_title_from_markdown(markdown)
            
            # Clean text
            title = title.strip() if title else "Untitled"
            text = _clean_extracted_text(text, title=title) if text else ""
            
            # Count words
            word_count = len(text.split())
            
            if word_count < MIN_WORD_COUNT:
                raise Crawl4AIError(
                    f"Insufficient content extracted ({word_count} words). "
                    "Could not extract article content from this URL. "
                    "Please paste the article text manually."
                )
            
            # Create preview
            text_preview = _create_preview(text, max_chars=200)
            
            return {
                "url": url,
                "title": title,
                "text": text,
                "markdown": markdown,
                "word_count": word_count,
                "text_preview": text_preview
            }
    
    except httpx.TimeoutException:
        raise Crawl4AIError(
            "Crawl4AI service timed out. "
            "Could not extract article content from this URL. "
            "Please paste the article text manually."
        )
    except httpx.HTTPError as e:
        logger.error(f"Crawl4AI HTTP error: {str(e)}")
        raise Crawl4AIError(
            f"Crawl4AI service error: {str(e)}. "
            "Could not extract article content from this URL. "
            "Please paste the article text manually."
        )
    except Crawl4AIError:
        raise
    except Exception as e:
        logger.error(f"Error crawling {url}: {str(e)}")
        raise Crawl4AIError(
            f"Failed to extract article content: {str(e)}. "
            "Could not extract article content from this URL. "
            "Please paste the article text manually."
        )


def _markdown_to_text(markdown: str) -> str:
    """
    Convert markdown to plain text by removing markdown syntax.
    
    Args:
        markdown: Markdown formatted text
        
    Returns:
        Plain text version
    """
    text = re.sub(r'\[[^\]]*\]\(\s*(?:javascript:;?|javascript:void\(0\)|#)?\s*\)', '', markdown, flags=re.IGNORECASE)
    text = re.sub(r'\[\[[^\]]+\]\]\([^\)]+\)', '', text)
    
    # Remove markdown links
    text = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', text)
    
    # Remove markdown images. Some image URLs contain parentheses, so keep this line-scoped.
    text = re.sub(r'!\[[^\]]*\]\([^\n]*\)', '', text)
    
    # Remove markdown headers
    text = re.sub(r'^#{1,6}\s+', '', text, flags=re.MULTILINE)
    
    # Remove markdown bold/italic
    text = re.sub(r'[*_]{1,2}([^*_]+)[*_]{1,2}', r'\1', text)
    
    # Remove code blocks
    text = re.sub(r'```[\s\S]*?```', '', text)
    text = re.sub(r'`([^`]+)`', r'\1', text)
    
    # Remove horizontal rules
    text = re.sub(r'^(-{3,}|_{3,}|\*{3,})$', '', text, flags=re.MULTILINE)
    
    # Clean up whitespace
    lines = (line.strip() for line in text.splitlines())
    text = '\n'.join(line for line in lines if line)
    
    return text.strip()


def _clean_extracted_text(text: str, title: str = "") -> str:
    """
    Remove obvious crawler/navigation noise without stripping article content.
    """
    text = re.sub(r'javascript:\s*(?:void\(0\))?;?', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\[[^\]]*\]\(\s*(?:#|javascript:[^)]+)?\s*\)', '', text, flags=re.IGNORECASE)

    noisy_exact = {
        "jump to content",
        "main menu",
        "navigation",
        "footer",
        "privacy policy",
        "terms of service",
        "contact us",
        "about us",
        "follow us",
        "share this",
        "advertisement",
    }
    noisy_prefixes = (
        "move to sidebar",
        "skip to",
        "sign in",
        "log in",
        "subscribe",
    )

    cleaned_lines = []
    previous = None
    for raw_line in text.splitlines():
        line = " ".join(raw_line.split())
        if not line:
            continue
        line = re.sub(r'^\S+\.(?:jpg|jpeg|png|gif|webp)\)\s*', '', line, flags=re.IGNORECASE)

        normalized = line.strip(" -*|").lower()
        if normalized in noisy_exact or normalized.startswith(noisy_prefixes):
            continue
        if "this article may be" in normalized or "when this tag was added" in normalized:
            continue
        if len(normalized) <= 2:
            continue
        if line == previous:
            continue

        cleaned_lines.append(line)
        previous = line

    cleaned_lines = _drop_lines_before_title(cleaned_lines, title)
    cleaned_lines = _drop_language_menu_after_title(cleaned_lines)
    return "\n".join(cleaned_lines).strip()


def _drop_lines_before_title(lines, title: str):
    if not title:
        return lines

    title_key = _normalize_heading(title)
    title_key = title_key.replace(" wikipedia", "").strip()
    if not title_key:
        return lines

    for index, line in enumerate(lines):
        line_key = _normalize_heading(line)
        if line_key == title_key or line_key.startswith(f"{title_key} "):
            return lines[index:]
    return lines


def _normalize_heading(text: str) -> str:
    text = re.sub(r'\([^)]*\)', '', text)
    text = re.sub(r'[^a-z0-9]+', ' ', text.lower())
    return " ".join(text.split())


def _drop_language_menu_after_title(lines):
    if len(lines) < 3:
        return lines

    if re.fullmatch(r'\d+\s+languages?', lines[1].strip(), flags=re.IGNORECASE):
        for index in range(2, len(lines)):
            line = lines[index].strip()
            if len(line) >= 80 and "." in line:
                return [lines[0], *lines[index:]]
    return lines


def _extract_title_from_markdown(markdown: str) -> str:
    """
    Extract title from markdown content.
    Looks for first H1 heading or uses first line if it looks like a title.
    
    Args:
        markdown: Markdown content
        
    Returns:
        Extracted title or empty string
    """
    lines = markdown.split('\n')
    
    for line in lines:
        line = line.strip()
        
        # Look for H1 heading
        if line.startswith('# '):
            return line[2:].strip()
        
        # Look for other headings if no H1
        if line.startswith('## '):
            return line[3:].strip()
    
    # Fallback to first non-empty line if it's short
    for line in lines:
        line = line.strip()
        if line and len(line) < 150:
            return line
    
    return ""


def _create_preview(text: str, max_chars: int = 200) -> str:
    """
    Create a text preview by truncating to max characters.
    
    Args:
        text: Full text
        max_chars: Maximum preview length
        
    Returns:
        Text preview
    """
    if len(text) <= max_chars:
        return text
    
    # Truncate and add ellipsis at word boundary
    preview = text[:max_chars]
    last_space = preview.rfind(' ')
    
    if last_space > max_chars * 0.8:  # Only truncate at word if close to limit
        preview = preview[:last_space]
    
    return preview.rstrip() + "..."



