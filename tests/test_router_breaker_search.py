import httpx
import pytest

from app.breaker import CircuitBreaker
from app.errors import CircuitOpen, RouterError, SearchBackendError, SearchTimeout, SearchUnavailable, ToolsUnsupported
from app.router import classify, route
from app.search import SearchResult, SearxngBackend, WebSearch, clean

from .conftest import RESULTS, FakeBackend, FakeLLM, text, tool

SYSTEM = "You are a test assistant."


# --- router ---------------------------------------------------------------
def test_tool_call_routes_to_knowledge_base():
    llm = FakeLLM(tool("search_knowledge_base", "annual leave days"))
    decision = route(llm, "How much leave do I get?", SYSTEM)
    assert (decision.route, decision.query, decision.mode) == ("kb", "annual leave days", "tools")
    assert llm.calls[0]["tools"], "mode A must offer the tools"


def test_tool_call_routes_to_web():
    decision = route(FakeLLM(tool("search_web", "weather Lahore")), "Weather tomorrow?", SYSTEM)
    assert (decision.route, decision.query) == ("web", "weather Lahore")


def test_plain_reply_is_a_direct_answer_with_one_model_call():
    llm = FakeLLM(text("Hello! How can I help?"))
    decision = route(llm, "Hello", SYSTEM)
    assert (decision.route, decision.reply) == ("direct", "Hello! How can I help?")
    assert len(llm.calls) == 1


def test_model_without_tool_support_falls_back_to_classifier():
    llm = FakeLLM(ToolsUnsupported("model does not support tools"), text('{"action": "search_kb", "query": "leave"}'))
    decision = route(llm, "How much leave do I get?", SYSTEM)
    assert (decision.route, decision.query, decision.mode) == ("kb", "leave", "classifier")
    assert llm.calls[1]["json_mode"] is True and llm.calls[1]["tools"] is None


def test_invented_tool_name_falls_back_to_classifier():
    llm = FakeLLM(tool("open_browser"), text('{"action": "search_web", "query": null}'))
    decision = route(llm, "Latest Python version?", SYSTEM)
    assert (decision.route, decision.query, decision.mode) == ("web", "Latest Python version?", "classifier")


def test_tool_call_written_as_text_is_still_read():
    llm = FakeLLM(text('{"name": "search_web", "arguments": {"query": "bitcoin price"}}'))
    decision = route(llm, "Bitcoin price?", SYSTEM)
    assert (decision.route, decision.query) == ("web", "bitcoin price")


def test_empty_reply_falls_back_to_classifier():
    llm = FakeLLM(text("   "), text('{"action": "direct", "query": null}'))
    assert route(llm, "Hi", SYSTEM).route == "direct"


def test_classifier_garbage_raises_router_error():
    with pytest.raises(RouterError):
        classify(FakeLLM(text("I think you should search the web")), "x")
    with pytest.raises(RouterError):
        classify(FakeLLM(text('{"action": "dance"}')), "x")


# --- circuit breaker ------------------------------------------------------
class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def boom():
    raise SearchBackendError("down")


def test_breaker_opens_after_five_failures_and_sixth_call_is_not_made():
    clock = Clock()
    breaker = CircuitBreaker(failure_threshold=5, reset_s=60, clock=clock)
    for _ in range(5):
        with pytest.raises(SearchBackendError):
            breaker.call(boom)
    assert breaker.state == "open"
    calls = []
    with pytest.raises(CircuitOpen):
        breaker.call(lambda: calls.append(1))
    assert calls == [], "an open breaker must not call the backend"


def test_breaker_tries_again_after_reset_and_closes_on_success():
    clock = Clock()
    breaker = CircuitBreaker(failure_threshold=2, reset_s=60, clock=clock)
    for _ in range(2):
        with pytest.raises(SearchBackendError):
            breaker.call(boom)
    clock.now = 59
    assert breaker.state == "open"
    clock.now = 60
    assert breaker.state == "half-open"
    assert breaker.call(lambda: "ok") == "ok"
    assert breaker.state == "closed"


def test_failed_trial_call_reopens_for_another_full_wait():
    clock = Clock()
    breaker = CircuitBreaker(failure_threshold=2, reset_s=60, clock=clock)
    for _ in range(2):
        with pytest.raises(SearchBackendError):
            breaker.call(boom)
    clock.now = 61
    with pytest.raises(SearchBackendError):
        breaker.call(boom)
    clock.now = 100
    assert breaker.state == "open"
    clock.now = 121
    assert breaker.state == "half-open"


def test_a_success_resets_the_failure_count():
    breaker = CircuitBreaker(failure_threshold=3, reset_s=60, clock=Clock())
    for _ in range(2):
        with pytest.raises(SearchBackendError):
            breaker.call(boom)
    breaker.call(lambda: None)
    for _ in range(2):
        with pytest.raises(SearchBackendError):
            breaker.call(boom)
    assert breaker.state == "closed"


# --- web search -----------------------------------------------------------
def make(backends, **kwargs):
    return WebSearch(backends, sleep=lambda s: None, **kwargs)


def test_retries_then_succeeds():
    backend = FakeBackend("a", [SearchBackendError("rate limited"), SearchTimeout("slow"), RESULTS])
    results, name = make([backend], retries=2).search("python")
    assert name == "a" and len(results) == 2 and backend.calls == 3


def test_falls_back_to_the_second_backend():
    first = FakeBackend("first", [SearchBackendError("down")])
    second = FakeBackend("second", [RESULTS])
    results, name = make([first, second], retries=1).search("python")
    assert name == "second" and first.calls == 2 and second.calls == 1


def test_open_breaker_skips_the_backend_without_calling_it():
    first = FakeBackend("first", [SearchBackendError("down")])
    second = FakeBackend("second", [RESULTS])
    web = make([first, second], retries=0, failure_threshold=5)
    for _ in range(5):
        web.search("python")
    assert first.calls == 5 and web.breakers["first"].state == "open"
    web.search("python")
    assert first.calls == 5, "the sixth search must not touch the failing backend"
    assert second.calls == 6


def test_all_backends_failing_raises_search_unavailable():
    with pytest.raises(SearchUnavailable):
        make([FakeBackend("only", [SearchBackendError("down")])], retries=0).search("python")
    with pytest.raises(SearchUnavailable):
        make([]).search("python")


def test_clean_drops_bad_and_repeated_addresses():
    results = clean(
        [
            SearchResult("ok", "https://example.org/a", ""),
            SearchResult("same", "https://example.org/a/", ""),
            SearchResult("no scheme", "example.org/b", ""),
            SearchResult("script", "javascript:alert(1)", ""),
            SearchResult("empty", "", ""),
        ]
    )
    assert [r.title for r in results] == ["ok"]


def test_searxng_backend_reads_the_json_format():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/search" and request.url.params["format"] == "json"
        return httpx.Response(200, json={"results": [{"title": "T", "url": "https://example.org/x", "content": "C"}]})

    backend = SearxngBackend("http://searx.test", transport=httpx.MockTransport(handler))
    assert backend.search("q", 5) == [SearchResult("T", "https://example.org/x", "C")]


def test_searxng_errors_are_typed():
    def forbidden(request):
        return httpx.Response(403)

    def slow(request):
        raise httpx.ReadTimeout("slow")

    with pytest.raises(SearchBackendError):
        SearxngBackend("http://searx.test", transport=httpx.MockTransport(forbidden)).search("q", 5)
    with pytest.raises(SearchTimeout):
        SearxngBackend("http://searx.test", transport=httpx.MockTransport(slow)).search("q", 5)
