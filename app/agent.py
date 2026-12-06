"""One chat turn: route, fetch what the route needs, answer, and check the links."""
from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .errors import KBError, SearchError, StartupError
from .router import Decision, route

log = logging.getLogger("rag.agent")

NOT_FOUND = (
    "I couldn't find that. It is not in the knowledge base, and web search is not available right now."
)

_URL = re.compile(r"https?://[^\s<>\"')\]]+")
_MD_LINK = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")


def load_persona(path: Path) -> str:
    """Build the system prompt from the persona file."""
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        name, role, instructions = data["name"], data["role"], data["instructions"]
    except Exception as exc:
        raise StartupError(f"persona file {path} is missing or invalid: {type(exc).__name__}: {exc}") from exc
    rules = "\n".join(f"- {rule}" for rule in data.get("style_rules", []))
    return f"You are {name}, {role}.\n{instructions.strip()}\n{rules}".strip()


@dataclass
class Answer:
    text: str
    route: str                       # the route that produced the answer: direct | kb | web | none
    router_mode: str                 # tools | classifier
    sources: list[dict] = field(default_factory=list)
    fallbacks: list[str] = field(default_factory=list)   # e.g. ["kb_empty"], ["kb_error"], ["web_unavailable"]
    removed_links: list[str] = field(default_factory=list)
    timings_ms: dict = field(default_factory=dict)


def _norm(url: str) -> str:
    return url.rstrip(".,;:!?").rstrip("/")


def strip_unknown_links(text: str, allowed: set[str]) -> tuple[str, list[str]]:
    """Remove every web address the model wrote that did not come from the search results.
    A markdown link keeps its words and loses its address; a bare address is deleted."""
    allowed_norm = {_norm(u) for u in allowed}
    removed: list[str] = []

    def md(match: re.Match) -> str:
        if _norm(match.group(2)) in allowed_norm:
            return match.group(0)
        removed.append(match.group(2))
        return match.group(1)

    text = _MD_LINK.sub(md, text)

    def bare(match: re.Match) -> str:
        if _norm(match.group(0)) in allowed_norm:
            return match.group(0)
        removed.append(match.group(0))
        return ""

    # Leave the markdown links that survived alone; check only the remaining bare addresses.
    parts = re.split(r"(\[[^\]]+\]\(https?://[^)\s]+\))", text)
    for i in range(0, len(parts), 2):
        parts[i] = _URL.sub(bare, parts[i])
    return "".join(parts), removed


class Agent:
    def __init__(self, llm, kb, web, system_prompt: str, max_results: int = 5):
        self._llm = llm
        self._kb = kb
        self._web = web
        self._system = system_prompt
        self._max_results = max_results

    def decide(self, message: str, history: list[dict] | None = None) -> Decision:
        return route(self._llm, message, self._system, history)

    def chat(self, message: str, history: list[dict] | None = None) -> Answer:
        timings: dict = {}
        started = time.perf_counter()
        decision = self.decide(message, history)
        timings["route"] = _ms(started)

        if decision.route == "direct":
            text = decision.reply
            if text is None:  # the classifier chose "direct", so the answer still has to be written
                t = time.perf_counter()
                text = self._llm.chat(
                    [{"role": "system", "content": self._system}, *(history or []), {"role": "user", "content": message}]
                ).content
                timings["answer"] = _ms(t)
            text, removed = strip_unknown_links(text, set())
            return Answer(text.strip(), "direct", decision.mode, removed_links=removed, timings_ms=timings)

        fallbacks: list[str] = []
        query = decision.query or message
        hits = []
        if decision.route == "kb":
            t = time.perf_counter()
            try:
                hits = self._kb.search(query)
                if not hits and query != message:
                    # The model rewrites the question into a search query, and the rewrite can
                    # score below the threshold when the question itself would not. Try both.
                    hits = self._kb.search(message)
                    if hits:
                        fallbacks.append("kb_retry_original_question")
                if not hits:
                    fallbacks.append("kb_empty")
            except KBError as exc:
                log.warning("knowledge base failed, trying the web", extra={"error": str(exc)})
                fallbacks.append("kb_error")
            timings["kb"] = _ms(t)

        if hits:
            context = "\n\n".join(f"[{hit.source}]\n{hit.text}" for hit in hits)
            instruction = (
                "Answer the question using only the document extracts below. "
                "Name the document each fact came from, in square brackets. "
                "If the extracts do not answer the question, say so. Do not write any web address."
            )
            sources = [{"type": "document", "source": h.source, "score": h.score} for h in hits]
            allowed: set[str] = set()
            used_route = "kb"
        else:
            t = time.perf_counter()
            try:
                results, backend = self._web.search(query, self._max_results)
            except SearchError as exc:
                log.warning("web search unavailable", extra={"error": str(exc)})
                results, backend = [], None
                fallbacks.append("web_unavailable")
            timings["web"] = _ms(t)
            if not results:
                if backend is not None:
                    fallbacks.append("web_empty")
                return Answer(NOT_FOUND, "none", decision.mode, fallbacks=fallbacks, timings_ms=timings)
            context = "\n\n".join(f"Title: {r.title}\nAddress: {r.url}\nText: {r.snippet}" for r in results)
            instruction = (
                "Answer the question using only the search results below. "
                "When you use a result, link it as [title](address) with its exact address. "
                "Never write an address that is not in the results. "
                "If the results do not answer the question, say so."
            )
            sources = [{"type": "web", "title": r.title, "url": r.url, "backend": backend} for r in results]
            allowed = {r.url for r in results}
            used_route = "web"

        t = time.perf_counter()
        reply = self._llm.chat(
            [
                {"role": "system", "content": f"{self._system}\n\n{instruction}"},
                *(history or []),
                {"role": "user", "content": f"{message}\n\n---\n{context}"},
            ]
        )
        timings["answer"] = _ms(t)
        text, removed = strip_unknown_links(reply.content, allowed)
        if removed:
            log.warning("removed links that were not in the results", extra={"count": len(removed)})
        timings["total"] = _ms(started)
        return Answer(text.strip(), used_route, decision.mode, sources, fallbacks, removed, timings)


def _ms(since: float) -> int:
    return int((time.perf_counter() - since) * 1000)
