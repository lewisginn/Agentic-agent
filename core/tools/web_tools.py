"""
web_tools.py
────────────
Web search and page-content extraction tools.
Uses DuckDuckGo (no API key required) for offline-friendly search.
Page content extraction uses trafilatura for clean text.

Set agent.tools.web_search: false in config.yaml to disable entirely.
"""

from __future__ import annotations

import logging
from typing import Optional

from config import get_config
from .tool_registry import ToolRegistry

logger = logging.getLogger(__name__)


def register_web_tools(registry: ToolRegistry) -> None:
    """Register web search tools into the provided registry."""

    cfg = get_config()
    enabled = cfg.get("agent.tools.web_search", True)

    registry.register(
        name="web_search",
        description=(
            "Search the web using DuckDuckGo (no API key required). "
            "Returns titles, URLs, and snippets for the top results. "
            "Use this for current events, documentation, or anything not in the knowledge base."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query":       {"type": "string",  "description": "The search query string."},
                "max_results": {"type": "integer", "description": "Number of results (default: 5, max: 10)."},
            },
            "required": ["query"],
        },
        func=_web_search,
        enabled=enabled,
    )

    registry.register(
        name="fetch_webpage",
        description=(
            "Fetch and extract the readable text content from a specific URL. "
            "Use this after web_search when you need the full page content."
        ),
        parameters={
            "type": "object",
            "properties": {
                "url":          {"type": "string",  "description": "The full URL to fetch."},
                "max_chars":    {"type": "integer", "description": "Max characters to return (default: 3000)."},
            },
            "required": ["url"],
        },
        func=_fetch_webpage,
        enabled=enabled,
    )


# ── Implementations ───────────────────────────────────────────

def _web_search(args: dict) -> str:
    query       = args.get("query", "").strip()
    max_results = min(args.get("max_results", 5), 10)

    if not query:
        return "[SearchError] Empty query."

    try:
        from duckduckgo_search import DDGS
    except ImportError:
        return "[SearchError] duckduckgo-search not installed. Run: pip install duckduckgo-search"

    cfg     = get_config()
    timeout = cfg.get("web_search.timeout_seconds", 10)

    try:
        results = []
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results):
                results.append(r)

        if not results:
            return f"No results found for: '{query}'"

        lines = [f"Search results for: '{query}'\n"]
        for i, r in enumerate(results, 1):
            lines.append(
                f"[{i}] {r.get('title', 'Untitled')}\n"
                f"    URL: {r.get('href', '')}\n"
                f"    {r.get('body', '')[:200]}\n"
            )
        return "\n".join(lines)

    except Exception as exc:
        return f"[SearchError] DuckDuckGo search failed: {exc}"


def _fetch_webpage(args: dict) -> str:
    url       = args.get("url", "").strip()
    max_chars = args.get("max_chars", 3000)

    if not url:
        return "[FetchError] No URL provided."

    try:
        import trafilatura
        downloaded = trafilatura.fetch_url(url)
        if downloaded is None:
            return f"[FetchError] Could not download: {url}"
        text = trafilatura.extract(downloaded)
        if not text:
            return f"[FetchError] Could not extract text from: {url}"
        text = text[:max_chars]
        if len(text) == max_chars:
            text += "\n… (content truncated)"
        return f"[Content from {url}]\n\n{text}"
    except ImportError:
        # Fallback to requests + basic strip
        try:
            import requests
            from bs4 import BeautifulSoup
            r = requests.get(url, timeout=10, headers={"User-Agent": "LocalAgent/1.0"})
            soup = BeautifulSoup(r.text, "html.parser")
            text = soup.get_text(separator="\n", strip=True)[:max_chars]
            return f"[Content from {url}]\n\n{text}"
        except Exception as exc:
            return f"[FetchError] Could not fetch {url}: {exc}"
    except Exception as exc:
        return f"[FetchError] {exc}"
