"""The HTTP service.

Run:  uvicorn app.main:app --port 8000
"""
from __future__ import annotations

import json
import logging
import tempfile
import threading
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import errors as E
from .agent import Agent, load_persona
from .config import Settings
from .kb import SUPPORTED, KnowledgeBase
from .ollama import OllamaClient, has_model
from .search import DdgsBackend, SearxngBackend, WebSearch

log = logging.getLogger("rag.api")

STATUS = {
    E.RateLimited: 429,
    E.UnsupportedDocument: 415,
    E.DocumentParseError: 400,
    E.KBIngestionError: 500,
    E.KBRetrievalError: 503,
    E.RouterError: 502,
    E.OllamaTimeout: 504,
    E.OllamaUnavailable: 503,
    E.ModelNotFound: 503,
    E.OllamaError: 502,
    E.SearchError: 503,
}


class JsonFormatter(logging.Formatter):
    """One JSON object per log line, with whatever was passed in `extra`."""

    _skip = set(logging.LogRecord("", 0, "", 0, "", (), None).__dict__) | {"message", "asctime"}

    def format(self, record: logging.LogRecord) -> str:
        out = {"time": self.formatTime(record), "level": record.levelname, "logger": record.name, "msg": record.getMessage()}
        out.update({k: v for k, v in record.__dict__.items() if k not in self._skip})
        if record.exc_info:
            out["exception"] = self.formatException(record.exc_info)
        return json.dumps(out, default=str)


def setup_logging(level: str) -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger("rag")
    root.handlers[:] = [handler]
    root.setLevel(level.upper())
    root.propagate = False


class RateLimiter:
    """At most `limit` calls per client in any 60-second window."""

    def __init__(self, limit: int, window_s: float = 60, clock=time.monotonic):
        self._limit, self._window, self._clock = limit, window_s, clock
        self._calls: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, client: str) -> None:
        now = self._clock()
        with self._lock:
            calls = self._calls[client]
            while calls and now - calls[0] >= self._window:
                calls.popleft()
            if len(calls) >= self._limit:
                raise E.RateLimited(f"more than {self._limit} requests in {self._window:g} s")
            calls.append(now)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    history: list[dict] = Field(default_factory=list, max_length=20)


def startup_check(llm: OllamaClient, settings: Settings) -> None:
    """Refuse to start if Ollama is down or a model has not been pulled."""
    try:
        pulled = llm.models()
    except E.OllamaError as exc:
        raise E.StartupError(f"Ollama check failed: {exc}. Start it with `ollama serve`.") from exc
    for model in (settings.llm_model, settings.embed_model):
        if not has_model(pulled, model):
            raise E.StartupError(f"model '{model}' is not pulled. Run `ollama pull {model}`.")


def build(settings: Settings) -> tuple[OllamaClient, KnowledgeBase, Agent]:
    llm = OllamaClient(
        settings.ollama_url, settings.llm_model, settings.embed_model, settings.llm_timeout_s, settings.embed_timeout_s
    )
    startup_check(llm, settings)
    kb = KnowledgeBase.open(
        settings.chroma_path,
        settings.collection,
        llm.embed,
        threshold=settings.kb_threshold,
        top_k=settings.kb_top_k,
        chunk_chars=settings.chunk_chars,
        chunk_overlap=settings.chunk_overlap,
    )
    backends = []
    if settings.searxng_url:
        backends.append(SearxngBackend(settings.searxng_url, settings.search_timeout_s))
    backends.append(DdgsBackend(settings.search_timeout_s))
    web = WebSearch(backends, settings.search_retries, settings.breaker_failures, settings.breaker_reset_s)
    agent = Agent(llm, kb, web, load_persona(settings.persona_path), settings.search_max_results)
    return llm, kb, agent


def create_app(settings: Settings | None = None, parts: tuple | None = None) -> FastAPI:
    """`parts` is (llm, kb, agent). The tests pass fakes; the real service builds them at start-up."""
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        setup_logging(settings.log_level)
        app.state.llm, app.state.kb, app.state.agent = parts or build(settings)
        log.info("service started", extra={"llm": settings.llm_model, "embed": settings.embed_model})
        yield

    app = FastAPI(title="local-rag-agent", lifespan=lifespan)
    limiter = RateLimiter(settings.rate_limit_per_minute)

    @app.middleware("http")
    async def request_log(request: Request, call_next):
        request.state.request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        started = time.perf_counter()
        response = await call_next(request)
        response.headers["x-request-id"] = request.state.request_id
        log.info(
            "request",
            extra={
                "request_id": request.state.request_id,
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "ms": int((time.perf_counter() - started) * 1000),
            },
        )
        return response

    @app.exception_handler(E.RagError)
    async def rag_error(request: Request, exc: E.RagError):
        status = next((code for cls, code in STATUS.items() if isinstance(exc, cls)), 500)
        request_id = getattr(request.state, "request_id", None)
        log.error("request failed", extra={"request_id": request_id, "error": type(exc).__name__, "detail": str(exc)})
        return JSONResponse(
            status_code=status, content={"error": type(exc).__name__, "message": str(exc), "request_id": request_id}
        )

    @app.post("/chat")
    def chat(body: ChatRequest, request: Request):
        limiter.check(request.client.host if request.client else "unknown")
        answer = request.app.state.agent.chat(body.message, body.history)
        log.info(
            "chat",
            extra={
                "request_id": request.state.request_id,
                "route": answer.route,
                "router_mode": answer.router_mode,
                "fallbacks": answer.fallbacks,
                "removed_links": len(answer.removed_links),
                "timings_ms": answer.timings_ms,
            },
        )
        return asdict(answer)

    @app.get("/health")
    def health(request: Request):
        llm, kb = request.app.state.llm, request.app.state.kb
        try:
            pulled = llm.models()
            checks = {"ollama_llm": has_model(pulled, llm.llm_model), "ollama_embed": has_model(pulled, llm.embed_model)}
        except E.OllamaError:
            checks = {"ollama_llm": False, "ollama_embed": False}
        checks["knowledge_base"] = kb.writable()
        ok = all(checks.values())
        return JSONResponse(status_code=200 if ok else 503, content={"status": "ok" if ok else "down", "checks": checks})

    @app.post("/documents")
    def upload(file: UploadFile, request: Request):
        name = Path(file.filename or "upload").name
        if Path(name).suffix.lower() not in SUPPORTED:
            raise E.UnsupportedDocument(f"{name}: only {', '.join(sorted(SUPPORTED))} files are read")
        data = file.file.read(settings.max_upload_mb * 1024 * 1024 + 1)
        if len(data) > settings.max_upload_mb * 1024 * 1024:
            return JSONResponse(status_code=413, content={"error": "TooLarge", "message": f"limit is {settings.max_upload_mb} MB"})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / name
            path.write_bytes(data)
            result = request.app.state.kb.ingest_file(path, source=name)
        return asdict(result)

    @app.get("/documents")
    def documents(request: Request):
        return request.app.state.kb.documents()

    return app


def __getattr__(name: str):
    # `uvicorn app.main:app` builds the real service; importing this module in tests does not.
    if name == "app":
        return create_app()
    raise AttributeError(name)
