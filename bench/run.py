"""Live benchmark against a running Ollama. Not part of the unit tests.

    python -m bench.run routing   --set dev
    python -m bench.run routing   --set dev --classifier   # as if the model had no tool support
    python -m bench.run threshold --set dev
    python -m bench.run answers   --set heldout          # knowledge-base answers
    python -m bench.run web       --set heldout          # live web search, needs the network

Results are printed and saved to bench/results/.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import time
import uuid
from datetime import datetime
from pathlib import Path

from app.agent import Agent, load_persona, strip_unknown_links
from app.config import Settings
from app.errors import ToolsUnsupported
from app.kb import KnowledgeBase, make_collection
from app.ollama import OllamaClient
from app.search import DdgsBackend, WebSearch

HERE = Path(__file__).parent
ROOT = HERE.parent


def load(name: str) -> list[dict]:
    return [json.loads(line) for line in (HERE / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]


class NoTools(OllamaClient):
    """Behaves like a model without tool support, so the classifier mode can be measured."""

    def chat(self, messages, tools=None, json_mode=False, temperature=0.0):
        if tools:
            raise ToolsUnsupported("tool use switched off for this run")
        return super().chat(messages, json_mode=json_mode, temperature=temperature)


FORCE_CLASSIFIER = False


def setup(settings: Settings):
    import chromadb

    llm = (NoTools if FORCE_CLASSIFIER else OllamaClient)(
        settings.ollama_url, settings.llm_model, settings.embed_model, settings.llm_timeout_s, settings.embed_timeout_s
    )
    kb = KnowledgeBase(
        make_collection(chromadb.EphemeralClient(), f"bench-{uuid.uuid4().hex[:8]}"),
        llm.embed,
        threshold=settings.kb_threshold,
        top_k=settings.kb_top_k,
        chunk_chars=settings.chunk_chars,
        chunk_overlap=settings.chunk_overlap,
    )
    for doc in sorted((ROOT / "sample_kb").glob("*.md")):
        kb.ingest_file(doc)
    web = WebSearch([DdgsBackend(settings.search_timeout_s)], settings.search_retries)
    agent = Agent(llm, kb, web, load_persona(ROOT / "persona.yaml"), settings.search_max_results)
    return llm, kb, agent


def save(kind: str, set_name: str, settings: Settings, summary: dict, rows: list[dict]) -> None:
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = out / f"{kind}{'-classifier' if FORCE_CLASSIFIER else ''}-{set_name}-{stamp}.json"
    path.write_text(
        json.dumps(
            {
                "kind": kind,
                "set": set_name,
                "when": datetime.now().isoformat(timespec="seconds"),
                "llm": settings.llm_model,
                "embed": settings.embed_model,
                "threshold": settings.kb_threshold,
                "summary": summary,
                "rows": rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nsaved {path.relative_to(ROOT)}")


def routing(set_name: str, settings: Settings) -> None:
    _, _, agent = setup(settings)
    agent.decide("Hi")  # load the model, so the first timing is not a cold start
    rows = []
    for item in load(set_name):
        started = time.perf_counter()
        try:
            decision = agent.decide(item["q"])
            got, mode = decision.route, decision.mode
        except Exception as exc:
            got, mode = f"error:{type(exc).__name__}", "-"
        ms = int((time.perf_counter() - started) * 1000)
        rows.append({"id": item["id"], "expected": item["route"], "got": got, "mode": mode, "ms": ms, "q": item["q"]})
        print(f"{item['id']}  {'ok  ' if got == item['route'] else 'MISS'}  expected {item['route']:6} got {got:6} {mode:10} {ms:6} ms  {item['q'][:60]}")
    per_class = {
        c: f"{sum(r['got'] == c for r in rows if r['expected'] == c)} of {sum(r['expected'] == c for r in rows)}"
        for c in ("direct", "kb", "web")
    }
    direct_ms = [r["ms"] for r in rows if r["expected"] == "direct" and r["got"] == "direct"]
    summary = {
        "correct": sum(r["got"] == r["expected"] for r in rows),
        "total": len(rows),
        "per_class": per_class,
        "modes": {m: sum(r["mode"] == m for r in rows) for m in sorted({r["mode"] for r in rows})},
        "direct_reply_ms_median": int(statistics.median(direct_ms)) if direct_ms else None,
        "direct_reply_ms_max": max(direct_ms) if direct_ms else None,
    }
    print("\n", json.dumps(summary, indent=2))
    save("routing", set_name, settings, summary, rows)


def threshold(set_name: str, settings: Settings) -> None:
    _, kb, _ = setup(settings)
    rows = []
    for item in load(set_name):
        hits = kb.scores(item["q"], top_k=1)
        top = hits[0] if hits else None
        rows.append(
            {
                "id": item["id"],
                "route": item["route"],
                "score": top.score if top else 0.0,
                "source": top.source if top else None,
                "right_doc": bool(top and top.source == item.get("doc")),
            }
        )
    kb_rows = [r for r in rows if r["route"] == "kb"]
    other = [r for r in rows if r["route"] != "kb"]
    for r in sorted(rows, key=lambda r: -r["score"]):
        print(f"{r['id']}  {r['route']:6}  {r['score']:.3f}  {r['source']}")
    t = settings.kb_threshold
    summary = {
        "threshold": t,
        "kb_lowest_score": min(r["score"] for r in kb_rows),
        "other_highest_score": max(r["score"] for r in other),
        "kb_right_doc_and_above": f"{sum(r['right_doc'] and r['score'] >= t for r in kb_rows)} of {len(kb_rows)}",
        "other_below": f"{sum(r['score'] < t for r in other)} of {len(other)}",
    }
    print("\n", json.dumps(summary, indent=2))
    save("threshold", set_name, settings, summary, rows)


def answers(set_name: str, settings: Settings) -> None:
    _, _, agent = setup(settings)
    agent.decide("Hi")
    rows = []
    for item in (i for i in load(set_name) if i["route"] == "kb"):
        started = time.perf_counter()
        answer = agent.chat(item["q"])
        ms = int((time.perf_counter() - started) * 1000)
        has_fact = bool(re.search(item["expect"], answer.text, flags=re.IGNORECASE))
        # A knowledge-base answer should carry no web address at all.
        leftover = re.findall(r"https?://\S+", answer.text) if answer.route == "kb" else []
        rows.append(
            {
                "id": item["id"],
                "route": answer.route,
                "has_fact": has_fact,
                "ms": ms,
                "timings_ms": answer.timings_ms,
                "fallbacks": answer.fallbacks,
                "removed_links": answer.removed_links,
                "links_left": leftover,
                "answer": answer.text,
            }
        )
        print(f"{item['id']}  {'ok  ' if has_fact else 'MISS'}  route {answer.route:6} {ms:6} ms  {answer.text[:90]!r}")
    summary = {
        "has_expected_fact": f"{sum(r['has_fact'] for r in rows)} of {len(rows)}",
        "answered_from_kb": f"{sum(r['route'] == 'kb' for r in rows)} of {len(rows)}",
        "answer_ms_median": int(statistics.median(r["ms"] for r in rows)),
        "links_in_kb_answers": sum(len(r["links_left"]) for r in rows),
    }
    print("\n", json.dumps(summary, indent=2))
    save("answers", set_name, settings, summary, rows)


def web(set_name: str, settings: Settings) -> None:
    _, _, agent = setup(settings)
    agent.decide("Hi")
    rows = []
    for item in (i for i in load(set_name) if i["route"] == "web"):
        started = time.perf_counter()
        answer = agent.chat(item["q"])
        ms = int((time.perf_counter() - started) * 1000)
        allowed = {s["url"] for s in answer.sources if s.get("type") == "web"}
        _, not_allowed = strip_unknown_links(answer.text, allowed)  # anything this finds slipped through
        rows.append(
            {
                "id": item["id"],
                "route": answer.route,
                "results": len(allowed),
                "links_in_answer": len(re.findall(r"https?://", answer.text)),
                "invented_links_removed": len(answer.removed_links),
                "invented_links_left": len(not_allowed),
                "fallbacks": answer.fallbacks,
                "ms": ms,
                "answer": answer.text,
            }
        )
        r = rows[-1]
        print(f"{item['id']}  route {r['route']:6} results {r['results']} links {r['links_in_answer']} removed {r['invented_links_removed']} left {r['invented_links_left']} {ms:6} ms")
        time.sleep(2)  # be gentle with the search engines
    summary = {
        "queries": len(rows),
        "answered_from_web": sum(r["route"] == "web" for r in rows),
        "got_results": sum(r["results"] > 0 for r in rows),
        "answers_with_a_link": sum(r["links_in_answer"] > 0 for r in rows),
        "invented_links_removed": sum(r["invented_links_removed"] for r in rows),
        "invented_links_left": sum(r["invented_links_left"] for r in rows),
    }
    print("\n", json.dumps(summary, indent=2))
    save("web", set_name, settings, summary, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["routing", "threshold", "answers", "web"])
    parser.add_argument("--set", default="dev", choices=["dev", "heldout"])
    parser.add_argument("--classifier", action="store_true", help="measure the fallback classifier mode")
    args = parser.parse_args()
    FORCE_CLASSIFIER = args.classifier
    {"routing": routing, "threshold": threshold, "answers": answers, "web": web}[args.kind](args.set, Settings())
