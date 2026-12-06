import pytest

from app.agent import NOT_FOUND, Agent, load_persona, strip_unknown_links
from app.errors import (
    DocumentParseError,
    KBRetrievalError,
    OllamaTimeout,
    SearchBackendError,
    StartupError,
    UnsupportedDocument,
)
from app.kb import KnowledgeBase, chunk_text, read_document
from app.search import WebSearch

from .conftest import RESULTS, FakeBackend, FakeLLM, text, tool

SYSTEM = "You are a test assistant."


# --- chunking -------------------------------------------------------------
def test_chunks_respect_the_size_and_keep_every_sentence():
    paragraphs = [f"Paragraph {i}. " + " ".join(f"Sentence {i}-{j} has some words." for j in range(12)) for i in range(6)]
    chunks = chunk_text("\n\n".join(paragraphs), size=300, overlap=40)
    assert len(chunks) > 6
    assert all(len(c) <= 300 + 40 + 2 for c in chunks)
    joined = " ".join(chunks)
    for i in range(6):
        for j in range(12):
            assert f"Sentence {i}-{j} has some words." in joined


def test_short_text_is_one_chunk_and_long_sentence_is_cut():
    assert chunk_text("One short paragraph.", size=300) == ["One short paragraph."]
    assert all(len(c) <= 100 for c in chunk_text("x" * 450, size=100, overlap=0))


# --- reading files --------------------------------------------------------
def test_unsupported_and_empty_files_are_typed_errors(tmp_path):
    exe = tmp_path / "tool.exe"
    exe.write_bytes(b"MZ")
    with pytest.raises(UnsupportedDocument):
        read_document(exe)
    empty = tmp_path / "empty.md"
    empty.write_text("   \n", encoding="utf-8")
    with pytest.raises(DocumentParseError):
        read_document(empty)
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"this is not a pdf")
    with pytest.raises(DocumentParseError):
        read_document(broken)


# --- ingest and search ----------------------------------------------------
def test_ingest_then_search_finds_the_right_document(kb, docs):
    first = kb.ingest_file(docs / "leave.md")
    kb.ingest_file(docs / "printer.md")
    assert first.chunks >= 1 and first.already_existed is False
    hits = kb.search("how many days of annual leave do staff get")
    assert hits and hits[0].source == "leave.md" and hits[0].score >= kb.threshold
    assert kb.search("error code E-41 take-up reel")[0].source == "printer.md"


def test_same_file_twice_is_not_stored_twice(kb, docs):
    first = kb.ingest_file(docs / "leave.md")
    again = kb.ingest_file(docs / "leave.md")
    assert again.already_existed is True and again.chunks == first.chunks
    assert kb.documents() == [
        {"source": "leave.md", "sha256": first.sha256, "chunks": first.chunks, "ingested_at": kb.documents()[0]["ingested_at"]}
    ]


def test_changed_file_replaces_its_old_chunks(kb, docs):
    kb.ingest_file(docs / "leave.md")
    (docs / "leave.md").write_text("# Leave\n\nFull-time staff now get 30 days of paid annual leave.", encoding="utf-8")
    kb.ingest_file(docs / "leave.md")
    texts = " ".join(h.text for h in kb.scores("annual leave days", top_k=10))
    assert "30 days" in texts and "24 days" not in texts
    assert len(kb.documents()) == 1


def test_unrelated_question_returns_nothing(kb, docs):
    kb.ingest_file(docs / "leave.md")
    assert kb.search("bitcoin exchange rate zurich") == []
    assert kb.scores("bitcoin exchange rate zurich"), "the raw scores are still available for measuring"


def test_empty_knowledge_base_returns_nothing(kb):
    assert kb.search("anything") == []


def test_embedding_failure_is_a_retrieval_error(kb, docs):
    kb.ingest_file(docs / "leave.md")

    def broken(texts):
        raise OllamaTimeout("embedding timed out")

    with pytest.raises(KBRetrievalError):
        KnowledgeBase(kb._collection, broken).search("leave")


# --- link check -----------------------------------------------------------
def test_links_not_in_the_results_are_removed():
    allowed = {"https://example.org/python/releases"}
    answer = (
        "See [the release notes](https://example.org/python/releases) and "
        "[this guide](https://made-up.example/guide), or go to https://booking.example/ now."
    )
    cleaned, removed = strip_unknown_links(answer, allowed)
    assert "[the release notes](https://example.org/python/releases)" in cleaned
    assert "this guide" in cleaned and "made-up.example" not in cleaned
    assert "booking.example" not in cleaned
    assert removed == ["https://made-up.example/guide", "https://booking.example/"]


def test_allowed_bare_link_with_trailing_full_stop_is_kept():
    cleaned, removed = strip_unknown_links("Read https://example.org/a.", {"https://example.org/a"})
    assert removed == [] and "https://example.org/a" in cleaned


# --- one chat turn --------------------------------------------------------
def agent_with(llm, kb, backends):
    return Agent(llm, kb, WebSearch(backends, retries=0, sleep=lambda s: None), SYSTEM)


def test_direct_answer_uses_one_model_call_and_no_search(kb):
    backend = FakeBackend("web", [RESULTS])
    llm = FakeLLM(text("Hello! How can I help?"))
    answer = agent_with(llm, kb, [backend]).chat("Hello")
    assert (answer.route, answer.text, answer.sources) == ("direct", "Hello! How can I help?", [])
    assert len(llm.calls) == 1 and backend.calls == 0


def test_knowledge_base_answer_names_its_documents(kb, docs):
    kb.ingest_file(docs / "leave.md")
    backend = FakeBackend("web", [RESULTS])
    llm = FakeLLM(tool("search_knowledge_base", "annual leave days staff"), text("You get 24 days [leave.md]."))
    answer = agent_with(llm, kb, [backend]).chat("How much leave do I get?")
    assert answer.route == "kb" and answer.fallbacks == [] and backend.calls == 0
    assert answer.sources[0]["source"] == "leave.md"
    assert "leave.md" in llm.calls[1]["messages"][-1]["content"], "the extract must be in the prompt"


def test_rewritten_query_that_misses_is_retried_with_the_original_question(kb, docs):
    kb.ingest_file(docs / "leave.md")
    backend = FakeBackend("web", [RESULTS])
    llm = FakeLLM(tool("search_knowledge_base", "vacation entitlement"), text("24 days [leave.md]."))
    answer = agent_with(llm, kb, [backend]).chat("How many days of annual leave do staff get?")
    assert answer.route == "kb" and answer.fallbacks == ["kb_retry_original_question"] and backend.calls == 0


def test_empty_knowledge_base_falls_back_to_the_web(kb):
    llm = FakeLLM(tool("search_knowledge_base", "zebra"), text("See [Downloads](https://example.org/python/downloads)."))
    answer = agent_with(llm, kb, [FakeBackend("web", [RESULTS])]).chat("zebra?")
    assert answer.route == "web" and answer.fallbacks == ["kb_empty"]
    assert {s["url"] for s in answer.sources} == {r.url for r in RESULTS}


def test_knowledge_base_error_falls_back_to_the_web():
    class BrokenKB:
        def search(self, query):
            raise KBRetrievalError("chroma is down")

    llm = FakeLLM(tool("search_knowledge_base"), text("From the web."))
    answer = agent_with(llm, BrokenKB(), [FakeBackend("web", [RESULTS])]).chat("leave?")
    assert answer.route == "web" and answer.fallbacks == ["kb_error"]


def test_web_down_gives_a_plain_message_and_no_second_model_call(kb):
    llm = FakeLLM(tool("search_web", "weather"))
    answer = agent_with(llm, kb, [FakeBackend("web", [SearchBackendError("down")])]).chat("Weather?")
    assert (answer.text, answer.route, answer.fallbacks) == (NOT_FOUND, "none", ["web_unavailable"])
    assert len(llm.calls) == 1


def test_invented_link_in_a_web_answer_is_removed(kb):
    llm = FakeLLM(
        tool("search_web", "python release"),
        text("Use [the notes](https://example.org/python/releases) or [this](https://invented.example/page)."),
    )
    answer = agent_with(llm, kb, [FakeBackend("web", [RESULTS])]).chat("Latest Python?")
    assert answer.removed_links == ["https://invented.example/page"]
    assert "invented.example" not in answer.text and "example.org/python/releases" in answer.text


def test_classifier_direct_route_writes_the_answer_in_a_second_call(kb):
    from app.errors import ToolsUnsupported

    llm = FakeLLM(ToolsUnsupported("no tools"), text('{"action": "direct", "query": null}'), text("Hi there."))
    answer = agent_with(llm, kb, []).chat("Hello")
    assert (answer.route, answer.router_mode, answer.text) == ("direct", "classifier", "Hi there.")


# --- persona --------------------------------------------------------------
def test_persona_file_builds_the_system_prompt(tmp_path):
    good = tmp_path / "p.yaml"
    good.write_text("name: Desk\nrole: an assistant\ninstructions: Be brief.\nstyle_rules:\n  - Plain words.\n", encoding="utf-8")
    prompt = load_persona(good)
    assert prompt.startswith("You are Desk, an assistant.") and "- Plain words." in prompt


def test_broken_persona_file_stops_start_up(tmp_path):
    bad = tmp_path / "p.yaml"
    bad.write_text("name: Desk\n", encoding="utf-8")
    with pytest.raises(StartupError):
        load_persona(bad)
    with pytest.raises(StartupError):
        load_persona(tmp_path / "missing.yaml")
