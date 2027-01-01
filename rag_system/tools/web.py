"""Web search for questions the documents can't answer: Tavily with a key, ddgs without.

Plain Python with no MCP code; ``rag_system/mcp_servers/web.py`` exposes it as a tool.

- With ``TAVILY_API_KEY`` set, a search calls Tavily's REST API (basic search, 1 credit).
- Without a key, or when Tavily answers with a quota or rate-limit error (HTTP 429, 432
  or 433), the search runs through ddgs, a metasearch library that needs no key.
- Every result becomes ``{title, url, snippet, published}`` (``WebResult``).
- Responses stay in an in-memory cache for ``cache_ttl_seconds`` (an hour by default),
  keyed by the normalized query and the result limit.
- Failures raise ``WebSearchError`` with a short message a language model can act on.
  The API key never appears in messages or logs.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Hashable, Iterable, Mapping
from datetime import date, datetime
from email.utils import parsedate_to_datetime
from typing import Any, Literal

import httpx
from ddgs import DDGS
from ddgs.exceptions import DDGSException, TimeoutException
from loguru import logger
from pydantic import BaseModel, ConfigDict

from rag_system.settings import get_settings, secret_value
from rag_system.settings.web_search import WebSearchSettings

TAVILY_SEARCH_URL = "https://api.tavily.com/search"
# Tavily's answers when a key is out of credits or sends too fast: 429 Too Many Requests,
# 432 key or plan limit exceeded, 433 pay-as-you-go limit exceeded.
TAVILY_FALLBACK_STATUSES = frozenset({429, 432, 433})
DEFAULT_RESULTS = 5
MAX_QUERY_CHARS = 400
SNIPPET_MAX_CHARS = 500
REASON_MAX_CHARS = 200
# ddgs raises DDGSException with this text when every engine answered with nothing.
DDGS_NO_RESULTS = "No results found."

Provider = Literal["tavily", "ddgs"]


class WebSearchError(Exception):
    """A search that failed. The message is short and says what to try next."""


class WebResult(BaseModel):
    """One search result."""

    model_config = ConfigDict(frozen=True, use_attribute_docstrings=True)

    title: str
    """Page title. May be empty."""

    url: str
    """Address of the page (http or https)."""

    snippet: str
    """A short extract of the page, at most 500 characters."""

    published: str | None = None
    """When the page was published or last updated (ISO 8601), or null when unknown."""


class WebSearchResponse(BaseModel):
    """The results of one search, best first."""

    model_config = ConfigDict(frozen=True, use_attribute_docstrings=True)

    provider: Provider
    """The service that answered: tavily, or ddgs (the keyless fallback)."""

    results: tuple[WebResult, ...]
    """Search results, best first. Empty when nothing was found."""


class TTLCache[V]:
    """A small thread-safe cache whose entries expire, least recently used dropped first."""

    def __init__(
        self,
        ttl_seconds: float,
        max_entries: int,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._ttl = ttl_seconds
        self._max_entries = max_entries
        self._clock = clock
        self._entries: OrderedDict[Hashable, tuple[float, V]] = OrderedDict()
        # The MCP server runs each tool call in a worker thread.
        self._lock = threading.Lock()

    def get(self, key: Hashable) -> V | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            expires_at, value = entry
            if self._clock() >= expires_at:
                del self._entries[key]
                return None
            self._entries.move_to_end(key)
            return value

    def put(self, key: Hashable, value: V) -> None:
        if self._ttl <= 0:
            return
        with self._lock:
            self._entries[key] = (self._clock() + self._ttl, value)
            self._entries.move_to_end(key)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


class _TavilyLimitError(Exception):
    """Tavily refused because of a quota or rate limit; the caller falls back to ddgs."""

    def __init__(self, status: int) -> None:
        super().__init__(f"Tavily answered HTTP {status}")
        self.status = status


class WebSearch:
    """Searches the web with Tavily or ddgs and caches the answers.

    One instance per server process, so the cache is shared by every call.
    """

    def __init__(
        self,
        settings: WebSearchSettings | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._settings = settings if settings is not None else get_settings().web_search
        self._cache: TTLCache[WebSearchResponse] = TTLCache(
            self._settings.cache_ttl_seconds, self._settings.cache_max_entries, clock
        )

    def search(self, query: str, max_results: int = DEFAULT_RESULTS) -> WebSearchResponse:
        """Search the web. ``max_results`` is capped at the ``max_results`` setting."""
        text = _clean_text(query)
        if not text:
            raise WebSearchError("query is empty; pass the words to search for")
        if len(text) > MAX_QUERY_CHARS:
            raise WebSearchError(
                f"query is longer than {MAX_QUERY_CHARS} characters; shorten it to the key words"
            )
        if max_results < 1:
            raise WebSearchError("max_results must be at least 1")
        limit = min(max_results, self._settings.max_results)

        key = (normalize_query(text), limit)
        cached = self._cache.get(key)
        if cached is not None:
            logger.debug("Web search answered from the cache ({} results)", len(cached.results))
            return cached

        started = time.perf_counter()
        response = self._search(text, limit)
        logger.info(
            "Web search via {}: {} results in {:.0f} ms",
            response.provider,
            len(response.results),
            (time.perf_counter() - started) * 1000,
        )
        self._cache.put(key, response)
        return response

    def _search(self, query: str, limit: int) -> WebSearchResponse:
        api_key = secret_value(self._settings.tavily_api_key)
        if api_key:
            try:
                return WebSearchResponse(
                    provider="tavily", results=self._tavily(query, limit, api_key)
                )
            except _TavilyLimitError as exc:
                logger.warning(
                    "Tavily answered HTTP {} (quota or rate limit); searching with ddgs instead",
                    exc.status,
                )
        return WebSearchResponse(provider="ddgs", results=self._ddgs(query, limit))

    def _tavily(self, query: str, limit: int, api_key: str) -> tuple[WebResult, ...]:
        timeout = self._settings.timeout_seconds
        payload = {
            "query": query,
            "search_depth": "basic",
            "max_results": limit,
            "include_published_date": True,
            "include_answer": False,
            "include_raw_content": False,
            "include_images": False,
        }
        try:
            with httpx.Client(timeout=timeout) as client:
                response = client.post(
                    TAVILY_SEARCH_URL,
                    json=payload,
                    headers={"Authorization": f"Bearer {api_key}"},
                )
        except httpx.TimeoutException as exc:
            raise WebSearchError(_timed_out(timeout)) from exc
        except httpx.RequestError as exc:
            raise WebSearchError(
                f"could not reach Tavily ({type(exc).__name__}); try again later"
            ) from exc

        status = response.status_code
        if status in TAVILY_FALLBACK_STATUSES:
            raise _TavilyLimitError(status)
        if status == 401:
            # Falling back here would hide a broken key, so the owner hears about it.
            raise WebSearchError(
                "Tavily rejected the API key (HTTP 401); fix TAVILY_API_KEY, "
                "or unset it to search with ddgs"
            )
        if status in (400, 422):
            raise WebSearchError(
                f"Tavily rejected the search (HTTP {status}): {_tavily_reason(response)}"
            )
        if status != 200:
            raise WebSearchError(f"Tavily failed (HTTP {status}); try again later")

        try:
            data = response.json()
        except ValueError:
            data = None
        items = data.get("results") if isinstance(data, dict) else None
        if not isinstance(items, list):
            raise WebSearchError("Tavily sent an unexpected response; try again later")
        return _collect(items, _from_tavily, limit)

    def _ddgs(self, query: str, limit: int) -> tuple[WebResult, ...]:
        timeout = self._settings.timeout_seconds
        try:
            items = DDGS(timeout=timeout).text(query, max_results=limit)
        except TimeoutException as exc:
            raise WebSearchError(_timed_out(timeout)) from exc
        except DDGSException as exc:
            if str(exc) == DDGS_NO_RESULTS:
                return ()
            reason = _shorten(_clean_text(str(exc)), REASON_MAX_CHARS)
            raise WebSearchError(f"web search failed (ddgs: {reason}); try again shortly") from exc
        return _collect(items, _from_ddgs, limit)


def normalize_query(query: str) -> str:
    """The cache's form of a query: single spaces, case folded."""
    return _clean_text(query).casefold()


def normalize_published(value: object) -> str | None:
    """A publication date as ISO 8601, or None when there is none or it can't be read.

    Tavily sends RFC 2822 dates ("Tue, 11 Mar 2025 17:00:00 GMT"); other sources send
    ISO 8601. A bare date stays a date.
    """
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    try:
        return date.fromisoformat(text).isoformat()
    except ValueError:
        pass
    try:
        return datetime.fromisoformat(text).isoformat()
    except ValueError:
        pass
    try:
        return parsedate_to_datetime(text).isoformat()
    except (TypeError, ValueError, IndexError):
        return None


def _from_tavily(item: Mapping[str, Any]) -> WebResult | None:
    url = _clean_url(item.get("url"))
    if url is None:
        return None
    return WebResult(
        title=_clean_text(item.get("title")),
        url=url,
        snippet=_shorten(_clean_text(item.get("content")), SNIPPET_MAX_CHARS),
        published=normalize_published(item.get("published_date")),
    )


def _from_ddgs(item: Mapping[str, Any]) -> WebResult | None:
    # Text results carry "href"; news results carry "url" and "date".
    url = _clean_url(item.get("href") or item.get("url"))
    if url is None:
        return None
    return WebResult(
        title=_clean_text(item.get("title")),
        url=url,
        snippet=_shorten(_clean_text(item.get("body")), SNIPPET_MAX_CHARS),
        published=normalize_published(item.get("date")),
    )


def _collect(
    items: Iterable[object],
    convert: Callable[[Mapping[str, Any]], WebResult | None],
    limit: int,
) -> tuple[WebResult, ...]:
    results: list[WebResult] = []
    for item in items:
        if not isinstance(item, Mapping):
            continue
        result = convert(item)
        if result is not None:
            results.append(result)
            if len(results) == limit:
                break
    return tuple(results)


def _clean_text(value: object) -> str:
    return " ".join(value.split()) if isinstance(value, str) else ""


def _clean_url(value: object) -> str | None:
    url = value.strip() if isinstance(value, str) else ""
    # Only web links: a "javascript:" or "file:" link must never reach a user's browser.
    return url if url.lower().startswith(("https://", "http://")) else None


def _shorten(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    cut = text[: limit - 1]
    space = cut.rfind(" ")
    if space > limit // 2:
        cut = cut[:space]
    return cut.rstrip() + "…"


def _timed_out(timeout: int) -> str:
    return f"web search timed out after {timeout} s; try again or use fewer words"


def _tavily_reason(response: httpx.Response) -> str:
    """Tavily's own explanation of a rejected request, shortened."""
    try:
        data = response.json()
    except ValueError:
        data = None
    detail = data.get("detail") if isinstance(data, dict) else None
    reason: object = None
    if isinstance(detail, dict):
        reason = detail.get("error")
    elif isinstance(detail, list) and detail and isinstance(detail[0], dict):
        reason = detail[0].get("msg")
    elif isinstance(detail, str):
        reason = detail
    text = _clean_text(reason)
    return _shorten(text, REASON_MAX_CHARS) if text else "no reason given"
