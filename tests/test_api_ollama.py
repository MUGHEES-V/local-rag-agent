import httpx
import pytest
from fastapi.testclient import TestClient

from app.agent import Agent
from app.config import Settings
from app.errors import (
    ModelNotFound,
    OllamaError,
    OllamaTimeout,
    OllamaUnavailable,
    StartupError,
    ToolsUnsupported,
)
from app.main import RateLimiter, create_app, startup_check
from app.ollama import OllamaClient, has_model
from app.search import WebSearch

from .conftest import RESULTS, FakeBackend, FakeLLM, text


# --- API ------------------------------------------------------------------
def client_for(llm, kb, **settings):
    agent = Agent(llm, kb, WebSearch([FakeBackend("web", [RESULTS])], retries=0), "You are a test assistant.")
    app = create_app(Settings(_env_file=None, **settings), parts=(llm, kb, agent))
    return TestClient(app)


def test_chat_returns_the_answer_and_a_request_id(kb):
    with client_for(FakeLLM(text("Hello!")), kb) as client:
        response = client.post("/chat", json={"message": "Hello"})
    assert response.status_code == 200
    body = response.json()
    assert body["text"] == "Hello!" and body["route"] == "direct" and "route" in body["timings_ms"]
    assert response.headers["x-request-id"]


def test_empty_message_is_rejected(kb):
    with client_for(FakeLLM(), kb) as client:
        assert client.post("/chat", json={"message": ""}).status_code == 422
        assert client.post("/chat", json={}).status_code == 422


def test_rate_limit_returns_429(kb):
    llm = FakeLLM(text("a"), text("b"), text("c"))
    with client_for(llm, kb, rate_limit_per_minute=2) as client:
        assert client.post("/chat", json={"message": "1"}).status_code == 200
        assert client.post("/chat", json={"message": "2"}).status_code == 200
        limited = client.post("/chat", json={"message": "3"})
    assert limited.status_code == 429 and limited.json()["error"] == "RateLimited"
    assert len(llm.calls) == 2, "a limited request must not reach the model"


def test_rate_limiter_window_slides():
    now = [0.0]
    limiter = RateLimiter(limit=2, window_s=60, clock=lambda: now[0])
    limiter.check("a")
    limiter.check("a")
    limiter.check("b")  # another client has its own count
    with pytest.raises(Exception):
        limiter.check("a")
    now[0] = 60.0
    limiter.check("a")


def test_model_timeout_becomes_a_typed_504(kb):
    with client_for(FakeLLM(OllamaTimeout("no answer in 120 s")), kb) as client:
        response = client.post("/chat", json={"message": "Hello"})
    assert response.status_code == 504
    assert response.json()["error"] == "OllamaTimeout" and response.json()["request_id"]


def test_health_reports_each_check(kb):
    llm = FakeLLM()
    with client_for(llm, kb) as client:
        ok = client.get("/health")
        llm.pulled = ["fake-llm"]
        down = client.get("/health")
    assert ok.status_code == 200 and ok.json()["checks"] == {"ollama_llm": True, "ollama_embed": True, "knowledge_base": True}
    assert down.status_code == 503 and down.json()["checks"]["ollama_embed"] is False


def test_upload_list_and_repeat_upload(kb):
    with client_for(FakeLLM(), kb) as client:
        files = {"file": ("leave.md", b"# Leave\n\nStaff get 24 days of annual leave.", "text/markdown")}
        first = client.post("/documents", files=files)
        again = client.post("/documents", files=files)
        listing = client.get("/documents")
    assert first.status_code == 200 and first.json()["already_existed"] is False and first.json()["chunks"] == 1
    assert again.json()["already_existed"] is True
    assert [d["source"] for d in listing.json()] == ["leave.md"]


def test_upload_rejects_wrong_type_empty_file_and_oversize(kb):
    with client_for(FakeLLM(), kb, max_upload_mb=1) as client:
        exe = client.post("/documents", files={"file": ("tool.exe", b"MZ", "application/octet-stream")})
        empty = client.post("/documents", files={"file": ("empty.md", b"", "text/markdown")})
        big = client.post("/documents", files={"file": ("big.txt", b"a" * (1024 * 1024 + 10), "text/plain")})
    assert (exe.status_code, exe.json()["error"]) == (415, "UnsupportedDocument")
    assert (empty.status_code, empty.json()["error"]) == (400, "DocumentParseError")
    assert big.status_code == 413


# --- start-up check -------------------------------------------------------
def ollama(handler) -> OllamaClient:
    return OllamaClient("http://ollama.test", "llm:7b", "embedder", transport=httpx.MockTransport(handler))


def test_start_up_refuses_when_ollama_is_down():
    def refuse(request):
        raise httpx.ConnectError("connection refused")

    with pytest.raises(StartupError, match="ollama serve"):
        startup_check(ollama(refuse), Settings(_env_file=None, llm_model="llm:7b", embed_model="embedder"))


def test_start_up_refuses_when_a_model_is_missing():
    def tags(request):
        return httpx.Response(200, json={"models": [{"name": "llm:7b"}]})

    with pytest.raises(StartupError, match="ollama pull embedder"):
        startup_check(ollama(tags), Settings(_env_file=None, llm_model="llm:7b", embed_model="embedder"))


def test_start_up_passes_when_both_models_are_pulled():
    def tags(request):
        return httpx.Response(200, json={"models": [{"name": "llm:7b"}, {"name": "embedder:latest"}]})

    startup_check(ollama(tags), Settings(_env_file=None, llm_model="llm:7b", embed_model="embedder"))


def test_has_model_matches_tags():
    pulled = ["bge-m3:latest", "qwen2.5:7b-instruct"]
    assert has_model(pulled, "bge-m3") and has_model(pulled, "qwen2.5:7b-instruct")
    assert not has_model(pulled, "qwen2.5:14b") and not has_model(pulled, "qwen2.5:7b")


# --- Ollama client --------------------------------------------------------
def test_chat_reads_tool_calls_and_sends_options():
    seen = {}

    def handler(request):
        import json

        seen.update(json.loads(request.content))
        return httpx.Response(
            200,
            json={"message": {"content": "", "tool_calls": [{"function": {"name": "search_web", "arguments": {"query": "x"}}}]}},
        )

    reply = ollama(handler).chat([{"role": "user", "content": "hi"}], tools=[{"type": "function"}])
    assert reply.tool_calls[0].name == "search_web" and reply.tool_calls[0].arguments == {"query": "x"}
    assert seen["stream"] is False and seen["model"] == "llm:7b" and seen["options"] == {"temperature": 0.0}


def test_ollama_failures_are_typed():
    def no_tools(request):
        return httpx.Response(400, json={"error": "registry.ollama.ai/library/x does not support tools"})

    def missing(request):
        return httpx.Response(404, json={"error": "model 'x' not found"})

    def server_error(request):
        return httpx.Response(500, json={"error": "out of memory"})

    def slow(request):
        raise httpx.ReadTimeout("slow")

    def refuse(request):
        raise httpx.ConnectError("refused")

    msg = [{"role": "user", "content": "hi"}]
    with pytest.raises(ToolsUnsupported):
        ollama(no_tools).chat(msg, tools=[{}])
    with pytest.raises(ModelNotFound):
        ollama(missing).chat(msg)
    with pytest.raises(OllamaError, match="500"):
        ollama(server_error).chat(msg)
    with pytest.raises(OllamaTimeout):
        ollama(slow).chat(msg)
    with pytest.raises(OllamaUnavailable):
        ollama(refuse).models()


def test_embed_checks_the_count():
    def one(request):
        return httpx.Response(200, json={"embeddings": [[0.1, 0.2]]})

    assert ollama(one).embed(["a"]) == [[0.1, 0.2]]
    assert ollama(one).embed([]) == []
    with pytest.raises(OllamaError):
        ollama(one).embed(["a", "b"])
