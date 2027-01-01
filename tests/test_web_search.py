"""Web search logic (`rag_system/tools/web.py`): Tavily, the ddgs fallback, the cache.

No real network: respx stands in for Tavily's REST API, and a fake class replaces
ddgs' `DDGS`. Under `respx.mock`, any HTTP request without a route fails the test.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import httpx
import pytest
import respx
from ddgs.exceptions import DDGSException, TimeoutException
from loguru import logger
from pydantic import SecretStr

from rag_system.settings.web_search import WebSearchSettings
from rag_system.tools import web
from rag_system.tools.web import (
    TAVILY_SEARCH_URL,
    WebResult,
    WebSearch,
    WebSearchError,
    normalize_query,
)

KEY = "tvly-test-key-123"

TAVILY_OK: dict[str, Any] = {
    "query": "latest langgraph release",
    "answer": None,
    "images": [],
    "response_time": 0.8,
    "results": [
        {
            "title": "  LangGraph 1.1 released ",
            "url": "https://example.com/langgraph-1-1",
            "content": "LangGraph 1.1 adds\n\n durable   execution. [...] More text.",
            "score": 0.91,
            "published_date": "Tue, 11 Mar 2025 17:00:00 GMT",
        },
        {
            "title": "LangGraph on PyPI",
            "url": "https://pypi.org/project/langgraph/",
            "content": "Building stateful, multi-actor applications with LLMs.",
            "score": 0.80,
            "published_date": None,
        },
    ],
}

DDGS_OK: list[dict[str, Any]] = [
    {
        "title": "LangGraph releases",
        "href": "https://github.com/langchain-ai/langgraph/releases",
        "body": "Release notes\nfor LangGraph.",
    },
    {"title": "LangGraph docs", "href": "https://docs.langchain.com/langgraph", "body": "Docs."},
]


class FakeDDGS:
    """Records how the tool calls ddgs and returns scripted results."""

    def __init__(self) -> None:
        self.results: list[dict[str, Any]] | Exception = DDGS_OK
        self.calls: list[dict[str, Any]] = []
        self.timeouts: list[int | None] = []

    def __call__(self, timeout: int | None = 5, **_: Any) -> FakeDDGS:
        self.timeouts.append(timeout)
        return self

    def text(self, query: str, **kwargs: Any) -> list[dict[str, Any]]:
        self.calls.append({"query": query, **kwargs})
        if isinstance(self.results, Exception):
            raise self.results
        return self.results


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def ddgs(monkeypatch: pytest.MonkeyPatch) -> FakeDDGS:
    fake = FakeDDGS()
    monkeypatch.setattr(web, "DDGS", fake)
    return fake


@pytest.fixture
def mock_http() -> Iterator[respx.MockRouter]:
    # assert_all_called=False: some tests check that a route was *not* used.
    with respx.mock(assert_all_called=False) as router:
        yield router


@pytest.fixture
def captured_logs() -> Iterator[list[str]]:
    lines: list[str] = []
    handler_id = logger.add(lines.append, level="DEBUG", format="{message}")
    yield lines
    logger.remove(handler_id)


def make_search(clock: FakeClock | None = None, **fields: Any) -> WebSearch:
    return WebSearch(WebSearchSettings(**fields), clock=clock or FakeClock())


def with_key(clock: FakeClock | None = None, **fields: Any) -> WebSearch:
    return make_search(clock, tavily_api_key=SecretStr(KEY), **fields)


def tavily_error(status: int, message: str = "error") -> httpx.Response:
    return httpx.Response(status, json={"detail": {"error": message}})


# --- Tavily ---------------------------------------------------------------------------


def test_uses_tavily_when_a_key_is_set(mock_http: respx.MockRouter, ddgs: FakeDDGS) -> None:
    route = mock_http.post(TAVILY_SEARCH_URL).mock(return_value=httpx.Response(200, json=TAVILY_OK))

    response = with_key().search("latest LangGraph release", max_results=3)

    assert response.provider == "tavily"
    assert route.call_count == 1
    assert ddgs.calls == []
    request = route.calls.last.request
    assert request.headers["Authorization"] == f"Bearer {KEY}"
    body = json.loads(request.content)
    assert body["query"] == "latest LangGraph release"
    assert body["max_results"] == 3
    # Basic search costs 1 credit; advanced costs 2.
    assert body["search_depth"] == "basic"
    assert body["include_published_date"] is True
    assert body["include_answer"] is False
    assert body["include_raw_content"] is False


def test_tavily_results_are_normalized(mock_http: respx.MockRouter, ddgs: FakeDDGS) -> None:
    mock_http.post(TAVILY_SEARCH_URL).mock(return_value=httpx.Response(200, json=TAVILY_OK))

    results = with_key().search("latest LangGraph release").results

    assert results == (
        WebResult(
            title="LangGraph 1.1 released",
            url="https://example.com/langgraph-1-1",
            snippet="LangGraph 1.1 adds durable execution. [...] More text.",
            published="2025-03-11T17:00:00+00:00",
        ),
        WebResult(
            title="LangGraph on PyPI",
            url="https://pypi.org/project/langgraph/",
            snippet="Building stateful, multi-actor applications with LLMs.",
            published=None,
        ),
    )
    assert set(results[0].model_dump()) == {"title", "url", "snippet", "published"}


def test_tavily_request_uses_the_timeout(mock_http: respx.MockRouter, ddgs: FakeDDGS) -> None:
    route = mock_http.post(TAVILY_SEARCH_URL).mock(return_value=httpx.Response(200, json=TAVILY_OK))

    with_key(timeout_seconds=7).search("q")

    timeout = route.calls.last.request.extensions["timeout"]
    assert timeout == {"connect": 7, "read": 7, "write": 7, "pool": 7}


@pytest.mark.parametrize("status", [429, 432, 433])
def test_falls_back_to_ddgs_on_quota_or_rate_limit(
    mock_http: respx.MockRouter, ddgs: FakeDDGS, status: int
) -> None:
    route = mock_http.post(TAVILY_SEARCH_URL).mock(return_value=tavily_error(status, "limit"))

    response = with_key().search("latest LangGraph release", max_results=2)

    assert route.call_count == 1
    assert response.provider == "ddgs"
    assert [r.url for r in response.results] == [d["href"] for d in DDGS_OK]
    assert ddgs.calls == [{"query": "latest LangGraph release", "max_results": 2}]


def test_fallback_is_logged_without_the_key(
    mock_http: respx.MockRouter, ddgs: FakeDDGS, captured_logs: list[str]
) -> None:
    mock_http.post(TAVILY_SEARCH_URL).mock(return_value=tavily_error(432, "plan limit"))

    with_key().search("q")

    assert any("432" in line and "ddgs" in line for line in captured_logs)
    assert all(KEY not in line for line in captured_logs)


def test_rejected_key_is_an_error_not_a_fallback(
    mock_http: respx.MockRouter, ddgs: FakeDDGS, captured_logs: list[str]
) -> None:
    mock_http.post(TAVILY_SEARCH_URL).mock(return_value=tavily_error(401, "Unauthorized"))

    with pytest.raises(WebSearchError, match="TAVILY_API_KEY") as caught:
        with_key().search("q")

    assert KEY not in str(caught.value)
    assert all(KEY not in line for line in captured_logs)
    assert ddgs.calls == []


@pytest.mark.parametrize("status", [400, 422])
def test_bad_request_passes_tavilys_reason_on(
    mock_http: respx.MockRouter, ddgs: FakeDDGS, status: int
) -> None:
    mock_http.post(TAVILY_SEARCH_URL).mock(
        return_value=tavily_error(status, "Query is too long. Max query length is 400.")
    )

    with pytest.raises(WebSearchError, match=r"Query is too long"):
        with_key().search("q")
    assert ddgs.calls == []


@pytest.mark.parametrize(
    ("response", "reason"),
    [
        (httpx.Response(400, json={"detail": "Invalid topic."}), "Invalid topic."),
        (httpx.Response(400, text="<html>Bad Request</html>"), "no reason given"),
        (httpx.Response(400, json={"detail": {"error": "  "}}), "no reason given"),
    ],
)
def test_other_rejection_shapes(
    mock_http: respx.MockRouter, ddgs: FakeDDGS, response: httpx.Response, reason: str
) -> None:
    mock_http.post(TAVILY_SEARCH_URL).mock(return_value=response)

    with pytest.raises(WebSearchError) as caught:
        with_key().search("q")
    assert str(caught.value) == f"Tavily rejected the search (HTTP 400): {reason}"


def test_validation_error_list_is_shortened(mock_http: respx.MockRouter, ddgs: FakeDDGS) -> None:
    detail = [{"loc": ["body", "query"], "msg": "Input should be a valid string"}]
    mock_http.post(TAVILY_SEARCH_URL).mock(
        return_value=httpx.Response(422, json={"detail": detail})
    )

    with pytest.raises(WebSearchError, match="422") as caught:
        with_key().search("q")
    assert len(str(caught.value)) < 300


def test_server_error_is_reported(mock_http: respx.MockRouter, ddgs: FakeDDGS) -> None:
    mock_http.post(TAVILY_SEARCH_URL).mock(return_value=httpx.Response(500, text="oops"))

    with pytest.raises(WebSearchError, match="500"):
        with_key().search("q")
    assert ddgs.calls == []


def test_timeout_is_reported(mock_http: respx.MockRouter, ddgs: FakeDDGS) -> None:
    mock_http.post(TAVILY_SEARCH_URL).mock(side_effect=httpx.ReadTimeout("slow"))

    with pytest.raises(WebSearchError, match="timed out after 10 s"):
        with_key().search("q")


def test_connection_error_is_reported(mock_http: respx.MockRouter, ddgs: FakeDDGS) -> None:
    mock_http.post(TAVILY_SEARCH_URL).mock(side_effect=httpx.ConnectError("no route"))

    with pytest.raises(WebSearchError, match="could not reach Tavily"):
        with_key().search("q")


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, text="<html>not json</html>"),
        httpx.Response(200, json=["not", "an", "object"]),
        httpx.Response(200, json={"results": "nope"}),
    ],
)
def test_malformed_tavily_answer_is_an_error(
    mock_http: respx.MockRouter, ddgs: FakeDDGS, response: httpx.Response
) -> None:
    mock_http.post(TAVILY_SEARCH_URL).mock(return_value=response)

    with pytest.raises(WebSearchError, match="unexpected response"):
        with_key().search("q")


def test_tavily_results_without_a_url_are_dropped(
    mock_http: respx.MockRouter, ddgs: FakeDDGS
) -> None:
    payload = {
        "results": [
            {"title": "no url", "content": "x"},
            {"title": "empty url", "url": " ", "content": "x"},
            {"title": "script", "url": "javascript:alert(1)", "content": "x"},
            {"title": "file", "url": "file:///etc/passwd", "content": "x"},
            "not a dict",
            {"url": "https://ok.example", "content": None, "title": None},
        ]
    }
    mock_http.post(TAVILY_SEARCH_URL).mock(return_value=httpx.Response(200, json=payload))

    results = with_key().search("q").results

    assert results == (WebResult(title="", url="https://ok.example", snippet="", published=None),)


def test_never_returns_more_than_asked(mock_http: respx.MockRouter, ddgs: FakeDDGS) -> None:
    many = {"results": [{"url": f"https://e.example/{i}", "title": "t"} for i in range(9)]}
    mock_http.post(TAVILY_SEARCH_URL).mock(return_value=httpx.Response(200, json=many))

    assert len(with_key().search("q", max_results=4).results) == 4


# --- ddgs (no key) --------------------------------------------------------------------


def test_uses_ddgs_without_a_key(mock_http: respx.MockRouter, ddgs: FakeDDGS) -> None:
    route = mock_http.post(TAVILY_SEARCH_URL)

    response = make_search(timeout_seconds=6).search("latest LangGraph release", max_results=2)

    assert route.call_count == 0
    assert response.provider == "ddgs"
    assert ddgs.timeouts == [6]
    assert ddgs.calls == [{"query": "latest LangGraph release", "max_results": 2}]
    assert response.results == (
        WebResult(
            title="LangGraph releases",
            url="https://github.com/langchain-ai/langgraph/releases",
            snippet="Release notes for LangGraph.",
            published=None,
        ),
        WebResult(
            title="LangGraph docs",
            url="https://docs.langchain.com/langgraph",
            snippet="Docs.",
            published=None,
        ),
    )


def test_ddgs_no_results_is_an_empty_list(ddgs: FakeDDGS) -> None:
    ddgs.results = DDGSException("No results found.")

    assert make_search().search("qwertyuiop asdfgh").results == ()


def test_ddgs_timeout_is_reported(ddgs: FakeDDGS) -> None:
    ddgs.results = TimeoutException("https://duckduckgo.com timed out")

    with pytest.raises(WebSearchError, match="timed out after 10 s"):
        make_search().search("q")


def test_ddgs_failure_is_reported(ddgs: FakeDDGS) -> None:
    ddgs.results = DDGSException("202 Ratelimit")

    with pytest.raises(WebSearchError, match=r"web search failed \(ddgs: 202 Ratelimit\)"):
        make_search().search("q")


def test_ddgs_dates_are_used_when_present(ddgs: FakeDDGS) -> None:
    ddgs.results = [
        {
            "title": "t",
            "href": "https://a.example",
            "body": "b",
            "date": "2026-12-30T08:15:00+00:00",
        },
        {"title": "t", "url": "https://b.example", "body": "b", "date": "yesterday-ish"},
        {"title": "no link", "body": "b"},
    ]

    results = make_search().search("q").results

    assert [r.published for r in results] == ["2026-12-30T08:15:00+00:00", None]
    assert [r.url for r in results] == ["https://a.example", "https://b.example"]


# --- Normalization --------------------------------------------------------------------


def test_long_snippets_are_cut(ddgs: FakeDDGS) -> None:
    ddgs.results = [{"title": "t", "href": "https://a.example", "body": "word " * 400}]

    snippet = make_search().search("q").results[0].snippet

    assert len(snippet) <= web.SNIPPET_MAX_CHARS
    assert snippet.endswith("…")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Tue, 11 Mar 2025 17:00:00 GMT", "2025-03-11T17:00:00+00:00"),
        ("2025-03-11T17:00:00Z", "2025-03-11T17:00:00+00:00"),
        # A bare date stays a date: midnight would claim a time nobody gave.
        ("2025-03-11", "2025-03-11"),
        ("not a date", None),
        ("", None),
        (None, None),
        (12345, None),
    ],
)
def test_published_dates_become_iso_8601(raw: object, expected: str | None) -> None:
    assert web.normalize_published(raw) == expected


def test_query_normalization() -> None:
    assert normalize_query("  Latest\tLangGraph   RELEASE \n") == "latest langgraph release"


# --- Input checks ---------------------------------------------------------------------


@pytest.mark.parametrize("query", ["", "   ", "\n\t"])
def test_empty_query_is_rejected(ddgs: FakeDDGS, query: str) -> None:
    with pytest.raises(WebSearchError, match="query is empty"):
        make_search().search(query)
    assert ddgs.calls == []


def test_overlong_query_is_rejected(ddgs: FakeDDGS) -> None:
    with pytest.raises(WebSearchError, match="400 characters"):
        make_search().search("x" * 401)
    assert ddgs.calls == []


def test_max_results_below_one_is_rejected(ddgs: FakeDDGS) -> None:
    with pytest.raises(WebSearchError, match="max_results"):
        make_search().search("q", max_results=0)


def test_max_results_is_capped_by_the_settings(ddgs: FakeDDGS) -> None:
    make_search(max_results=3).search("q", max_results=50)

    assert ddgs.calls[0]["max_results"] == 3


def test_default_result_count(ddgs: FakeDDGS) -> None:
    make_search().search("q")

    assert ddgs.calls[0]["max_results"] == web.DEFAULT_RESULTS


# --- Cache ----------------------------------------------------------------------------


def test_repeated_query_is_served_from_the_cache(
    mock_http: respx.MockRouter, ddgs: FakeDDGS
) -> None:
    route = mock_http.post(TAVILY_SEARCH_URL).mock(return_value=httpx.Response(200, json=TAVILY_OK))
    search = with_key()

    first = search.search("Latest LangGraph release", max_results=3)
    second = search.search("  latest   langgraph RELEASE ", max_results=3)

    assert route.call_count == 1
    assert second == first


def test_cache_is_keyed_by_the_result_limit(ddgs: FakeDDGS) -> None:
    search = make_search()

    search.search("q", max_results=2)
    search.search("q", max_results=3)
    search.search("q", max_results=2)

    assert [call["max_results"] for call in ddgs.calls] == [2, 3]


def test_requests_above_the_cap_share_one_entry(ddgs: FakeDDGS) -> None:
    search = make_search(max_results=4)

    search.search("q", max_results=9)
    search.search("q", max_results=4)

    assert len(ddgs.calls) == 1


def test_cache_entries_expire_after_the_ttl(ddgs: FakeDDGS) -> None:
    clock = FakeClock()
    search = make_search(clock, cache_ttl_seconds=3600)

    search.search("q")
    clock.now += 3599
    search.search("q")
    assert len(ddgs.calls) == 1

    clock.now += 2
    search.search("q")
    assert len(ddgs.calls) == 2


def test_ttl_zero_turns_the_cache_off(ddgs: FakeDDGS) -> None:
    search = make_search(cache_ttl_seconds=0)

    search.search("q")
    search.search("q")

    assert len(ddgs.calls) == 2


def test_cache_holds_at_most_max_entries(ddgs: FakeDDGS) -> None:
    search = make_search(cache_max_entries=2)

    for query in ("a", "b", "c"):
        search.search(query)
    search.search("c")  # still cached
    search.search("a")  # the least recently used entry was dropped

    assert [call["query"] for call in ddgs.calls] == ["a", "b", "c", "a"]


def test_a_cache_hit_keeps_an_entry(ddgs: FakeDDGS) -> None:
    search = make_search(cache_max_entries=2)

    search.search("a")
    search.search("b")
    search.search("a")  # hit: "a" is now the most recently used
    search.search("c")  # drops "b"
    search.search("a")  # still cached

    assert [call["query"] for call in ddgs.calls] == ["a", "b", "c"]


def test_errors_are_not_cached(ddgs: FakeDDGS) -> None:
    search = make_search()
    ddgs.results = DDGSException("boom")
    with pytest.raises(WebSearchError):
        search.search("q")

    ddgs.results = DDGS_OK
    assert search.search("q").results
    assert len(ddgs.calls) == 2


def test_fallback_results_are_cached(mock_http: respx.MockRouter, ddgs: FakeDDGS) -> None:
    route = mock_http.post(TAVILY_SEARCH_URL).mock(return_value=tavily_error(429))
    search = with_key()

    search.search("q")
    search.search("q")

    assert route.call_count == 1
    assert len(ddgs.calls) == 1


def test_cache_class_directly() -> None:
    clock = FakeClock()
    cache: web.TTLCache[str] = web.TTLCache(ttl_seconds=10, max_entries=2, clock=clock)

    assert cache.get(("k", 1)) is None
    cache.put(("k", 1), "v")
    assert cache.get(("k", 1)) == "v"
    assert len(cache) == 1
    clock.now += 11
    assert cache.get(("k", 1)) is None
    assert len(cache) == 0


def test_default_settings_come_from_get_settings(
    monkeypatch: pytest.MonkeyPatch, ddgs: FakeDDGS
) -> None:
    monkeypatch.setenv("RAG__WEB_SEARCH__MAX_RESULTS", "2")

    WebSearch().search("q", max_results=10)

    assert ddgs.calls[0]["max_results"] == 2
