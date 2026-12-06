"""Web search behind one interface, with retries and a circuit breaker per backend."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Callable, Protocol
from urllib.parse import urlsplit

import httpx

from .breaker import CircuitBreaker
from .errors import CircuitOpen, SearchBackendError, SearchTimeout, SearchUnavailable

log = logging.getLogger("rag.search")


@dataclass(frozen=True)
class SearchResult:
    title: str
    url: str
    snippet: str


class SearchBackend(Protocol):
    name: str

    def search(self, query: str, max_results: int) -> list[SearchResult]: ...


def _valid_url(url: str) -> bool:
    parts = urlsplit(url)
    return parts.scheme in ("http", "https") and bool(parts.netloc)


def clean(results: list[SearchResult]) -> list[SearchResult]:
    """Drop results without a real http(s) address, and repeats of the same address."""
    seen, kept = set(), []
    for r in results:
        key = r.url.rstrip("/")
        if _valid_url(r.url) and key not in seen:
            seen.add(key)
            kept.append(r)
    return kept


class SearxngBackend:
    """A self-hosted SearXNG instance (its JSON format must be enabled in settings.yml)."""

    name = "searxng"

    def __init__(self, base_url: str, timeout_s: float = 12, transport: httpx.BaseTransport | None = None):
        self._http = httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout_s, transport=transport)

    def search(self, query: str, max_results: int) -> list[SearchResult]:
        try:
            response = self._http.get("/search", params={"q": query, "format": "json"})
            response.raise_for_status()
            items = response.json().get("results", [])
        except httpx.TimeoutException as exc:
            raise SearchTimeout("SearXNG timed out") from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise SearchBackendError(f"SearXNG failed: {exc}") from exc
        return [
            SearchResult(str(i.get("title", "")), str(i.get("url", "")), str(i.get("content", "")))
            for i in items[:max_results]
        ]


class DdgsBackend:
    """The `ddgs` metasearch library. No key and nothing to host."""

    name = "ddgs"

    def __init__(self, timeout_s: float = 12):
        self._timeout = int(timeout_s)

    def search(self, query: str, max_results: int) -> list[SearchResult]:
        try:
            from ddgs import DDGS  # imported here so the tests do not need the package

            items = DDGS(timeout=self._timeout).text(query, max_results=max_results)
        except Exception as exc:  # the library raises its own error types
            if "timeout" in type(exc).__name__.lower():
                raise SearchTimeout(f"ddgs timed out: {exc}") from exc
            raise SearchBackendError(f"ddgs failed: {type(exc).__name__}: {exc}") from exc
        return [
            SearchResult(str(i.get("title", "")), str(i.get("href", "")), str(i.get("body", "")))
            for i in (items or [])
        ]


class WebSearch:
    """Tries each backend in order. A backend that keeps failing is skipped until its breaker resets."""

    def __init__(
        self,
        backends: list[SearchBackend],
        retries: int = 2,
        failure_threshold: int = 5,
        reset_s: float = 60,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._backends = backends
        self._retries = retries
        self._sleep = sleep
        self.breakers = {b.name: CircuitBreaker(failure_threshold, reset_s, clock) for b in backends}

    def _with_retries(self, backend: SearchBackend, query: str, max_results: int) -> list[SearchResult]:
        attempt = 0
        while True:
            try:
                return backend.search(query, max_results)
            except SearchBackendError:
                if attempt >= self._retries:
                    raise
                attempt += 1
                self._sleep(min(2.0**attempt, 10.0))

    def search(self, query: str, max_results: int = 5) -> tuple[list[SearchResult], str]:
        """Returns (results, name of the backend that answered)."""
        problems = []
        for backend in self._backends:
            try:
                found = self.breakers[backend.name].call(self._with_retries, backend, query, max_results)
            except CircuitOpen as exc:
                problems.append(f"{backend.name}: {exc}")
                continue
            except SearchBackendError as exc:
                log.warning("search backend failed", extra={"backend": backend.name, "error": str(exc)})
                problems.append(f"{backend.name}: {exc}")
                continue
            return clean(found), backend.name
        raise SearchUnavailable("; ".join(problems) or "no search backend is configured")
