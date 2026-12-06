# local-rag-agent

A question-answering service that runs on one machine. A router decides, for each message, whether to answer directly, search a local knowledge base, or search the web. It is FastAPI around Ollama and ChromaDB, with no paid API.

On a held-out set of 30 questions the router sent 29 the right way with `qwen2.5:7b-instruct`. The first version failed one of its six pass marks. The failure, its cause and the fix are in [Results](#results).

Written in December 2026. Everything under Results was measured on 7 December 2026 on one desktop PC (RTX 5080 16 GB, Ollama 0.35.1). The saved output of every run is in `bench/results/`.

## What it does

```
message
  └─ router ── direct ──────────────────────────► answer (one model call)
       │
       ├─ knowledge base ── chunks at or above the threshold ──► answer, naming the documents
       │        └─ nothing found, or ChromaDB failed
       │                 ▼
       └─ web search ── results ──► answer, linking only pages that were in the results
                └─ every backend failed ──► "I couldn't find that"
```

- **Two routing modes.** The router uses the model's tool-use API. If the model has no tool support, or replies with something unusable, it falls back to asking for a small JSON object.
- **Greetings do not touch the knowledge base.** A direct answer is one model call and no search.
- **A similarity threshold.** A chunk below it is not an answer. An empty result sends the question to the web.
- **No invented links.** Every web address in an answer is checked against the search results. One that was not in the results is removed, and the removal is logged.
- **Web search with a circuit breaker.** Each backend is retried, then skipped. After five failed searches in a row the breaker opens and the backend is not called for 60 seconds.
- **It refuses to start broken.** If Ollama is unreachable or a model has not been pulled, start-up stops with the command that fixes it.
- **The same file is not stored twice.** Files are identified by SHA-256. A changed file with the same name replaces its old chunks.
- Typed errors mapped to HTTP statuses, a per-client rate limit, a request id on every response, and one JSON log line per request.

## Run it

Needs Python 3.10 or newer and [Ollama](https://ollama.com) with two models pulled:

```bash
ollama pull qwen2.5:7b-instruct
ollama pull bge-m3

pip install -r requirements.txt
uvicorn app.main:app --port 8000
```

Load the sample documents and ask something:

```bash
for f in sample_kb/*.md; do curl -s -X POST localhost:8000/documents -F "file=@$f"; echo; done

curl -s localhost:8000/chat -H "content-type: application/json" \
  -d '{"message": "How many days of annual leave do full-time staff get?"}'
```

```json
{
  "text": "Full-time staff get 24 days of paid annual leave per calendar year. [leave-policy.md]",
  "route": "kb",
  "router_mode": "tools",
  "sources": [{"type": "document", "source": "leave-policy.md", "score": 0.67}],
  "fallbacks": [],
  "removed_links": [],
  "timings_ms": {"route": 240, "kb": 2650, "answer": 2900, "total": 5800}
}
```

The answer text above is an example of the shape; the figures in it are typical of the runs below.

| Endpoint | What it does |
|---|---|
| `POST /chat` | `{"message": "...", "history": []}`. Returns the answer, the route taken, the sources and the timings. |
| `POST /documents` | Upload a `.md`, `.txt` or `.pdf` file. |
| `GET /documents` | The stored files with their chunk counts. |
| `GET /health` | 200 when both models are pulled and the knowledge base responds, otherwise 503. |

Settings are environment variables with the prefix `RAG_`. See `.env.example`. Any other Ollama model works by changing `RAG_LLM_MODEL` and `RAG_EMBED_MODEL`; the threshold then has to be measured again.

## Results

The pass marks in [`bench/GATES.md`](bench/GATES.md) and both question files were written before the first run. `dev.jsonl` (30 questions) was for tuning. `heldout.jsonl` (30 questions) was run once after tuning stopped. Each set has 10 questions that should be answered directly, 10 for the knowledge base and 10 for the web. The knowledge base is five short documents about a made-up print shop (`sample_kb/`).

**Held-out set, first and only clean run**

| # | Gate | Pass mark | Result | |
|---|---|---|---|---|
| 1 | Routing | 27 of 30 | 29 of 30 | pass |
| 2 | Routing, worst class | 8 of 10 | 9 of 10 (knowledge base) | pass |
| 3 | Retrieval: right document at or above the threshold | 9 of 10 | 9 of 10 | pass |
| 4 | Threshold: other questions stay below it | 18 of 20 | 20 of 20 | pass |
| 5 | Knowledge-base answers containing the expected fact | 8 of 10 | **7 of 10** | **fail** |
| 6 | Links in answers that were not in the search results | 0 | 0 | pass |

**Why gate 5 failed.** Three knowledge-base questions were answered from the web. For two of them the model had rewritten the question into a shorter search query, and the rewritten query scored below the threshold although the question itself scored above it. The third question scores 0.488 against a threshold of 0.55 however it is phrased.

**The fix.** If the rewritten query finds nothing, the knowledge base is searched again with the original question. Re-run on the same held-out questions: 9 of 10. That number was measured after I had seen the held-out results, so it is not a clean held-out score. The remaining miss is the 0.488 question.

**Other measurements**

| | Tuning set | Held-out set |
|---|---|---|
| Routing, tool-use mode, first run | 29 of 30 | 29 of 30 |
| Routing, tool-use mode, after one prompt change | 29 of 30 (same miss) | not re-run |
| Routing, classifier mode (tool use switched off) | 29 of 30 | 29 of 30 |
| Time to route and answer a direct question, median | 0.21 s | 0.15 s |
| Time to a knowledge-base answer, median | 6.0 s | 6.0 s |

- The one prompt change I made after the first tuning run did not fix its miss. I stopped tuning there.
- **Web search, held-out, live network, 10 questions:** 9 returned results and were answered from them, 7 answers carried a link, the model wrote 1 address that was not in the results and it was removed, 0 such addresses were left. For 1 question the search backend failed after its retries and the service replied "I couldn't find that".
- **The 6 seconds for a knowledge-base answer** is about 0.2 s routing, 2.7 s embedding the query and 3.0 s writing the answer. Ollama showed only one model loaded at a time on this machine, which is consistent with it swapping the embedding model and the chat model on every request. I have not confirmed that or tried to tune it.

## Limits

- **Small test sets.** 30 questions each, written by me, about five documents written by me. This shows the service works as designed. It does not show how it would do on a real knowledge base.
- **The threshold sits in a narrow gap.** On the tuning set the lowest knowledge-base question scored 0.555 and the highest other question 0.544. On the held-out set one real knowledge-base question scored 0.488. With `bge-m3` the scores are close together, so the threshold is a weak second check. The router does most of the work.
- **One model, one machine.** Only `qwen2.5:7b-instruct` and `bge-m3` were run. Nothing was measured on CPU.
- **SearXNG was not run.** There is a SearXNG backend and it is tested against a simulated server. I had no instance to run it against. Live web search used the `ddgs` library.
- **Docker is untested.** The `Dockerfile` and `docker-compose.yml` are written and have never been built. Docker was not installed on the machine.
- **No streaming.** `/chat` returns the whole answer at once.
- **No load testing.** The rate limiter and the breaker keep their counts in memory, so they are per process.
- **Answer quality is only spot-checked.** Gate 5 looks for one expected fact with a regular expression. Nothing measures whether the rest of an answer is right.

## Tests

```bash
pip install pytest
pytest -q
```

55 tests, about one second, no Ollama and no network. They use a scripted fake model and a word-hashing fake embedder. They cover both routing modes and each fallback, the breaker (including "the sixth call is not made"), retries, the link check, ingestion, the API's error statuses, the rate limit and the start-up check.

The live benchmark is separate:

```bash
python -m bench.run routing   --set dev
python -m bench.run routing   --set dev --classifier
python -m bench.run threshold --set dev
python -m bench.run answers   --set dev
python -m bench.run web       --set dev      # needs the network
```

## Layout

```
app/        config, errors, ollama client, router, breaker, search, kb, agent, main (FastAPI)
bench/      GATES.md, dev.jsonl, heldout.jsonl, run.py, results/
sample_kb/  five documents about a made-up company
tests/      55 unit tests
persona.yaml
```

## Licence

MIT. See `LICENSE`.
