"""Fakes shared by the tests. Nothing here talks to Ollama or the network."""
from __future__ import annotations

import hashlib
import math
import re
import uuid

import pytest

from app.kb import KnowledgeBase, make_collection
from app.ollama import ChatReply, ToolCall
from app.search import SearchResult

DIM = 384


def fake_embed(texts: list[str]) -> list[list[float]]:
    """Bag of words hashed into a fixed-size vector, then normalised.
    Texts that share words score high; texts that share none score zero."""
    out = []
    for text in texts:
        vec = [0.0] * DIM
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        out.append([v / norm for v in vec])
    return out


class FakeLLM:
    """Returns the scripted replies in order and records every call."""

    llm_model = "fake-llm"
    embed_model = "fake-embed"

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls: list[dict] = []
        self.pulled = ["fake-llm", "fake-embed"]

    def chat(self, messages, tools=None, json_mode=False, temperature=0.0):
        self.calls.append({"messages": messages, "tools": tools, "json_mode": json_mode})
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def embed(self, texts):
        return fake_embed(texts)

    def models(self):
        return self.pulled


def text(content: str) -> ChatReply:
    return ChatReply(content=content)


def tool(name: str, query: str = "q") -> ChatReply:
    return ChatReply(content="", tool_calls=[ToolCall(name=name, arguments={"query": query})])


class FakeBackend:
    def __init__(self, name: str, outcomes: list):
        self.name = name
        self.outcomes = list(outcomes)   # each item: a list of SearchResult, or an Exception
        self.calls = 0

    def search(self, query, max_results):
        self.calls += 1
        outcome = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


RESULTS = [
    SearchResult("Python 3 release notes", "https://example.org/python/releases", "The latest stable release..."),
    SearchResult("Downloads", "https://example.org/python/downloads", "Download the installer..."),
]


@pytest.fixture
def kb():
    import chromadb

    collection = make_collection(chromadb.EphemeralClient(), f"test-{uuid.uuid4().hex}")
    return KnowledgeBase(collection, fake_embed, threshold=0.25, top_k=3, chunk_chars=300, chunk_overlap=40)


@pytest.fixture
def docs(tmp_path):
    (tmp_path / "leave.md").write_text(
        "# Leave\n\nFull-time staff get 24 days of paid annual leave per calendar year.\n\n"
        "Up to 5 unused days carry over into the next year.",
        encoding="utf-8",
    )
    (tmp_path / "printer.md").write_text(
        "# Printer\n\nError code E-41 means the take-up reel is jammed.\n\n"
        "Prints dry for 30 minutes before trimming.",
        encoding="utf-8",
    )
    return tmp_path
