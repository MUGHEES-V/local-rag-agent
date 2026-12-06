# Pass marks

Written on 7 December 2026, before the first live run. The query files in this folder were
written at the same time and are not edited after a run.

There are two query sets of 30 each: 10 that should be answered directly, 10 that need the
knowledge base, 10 that need the web.

- `dev.jsonl` is for tuning. Prompts and the similarity threshold may be changed after looking
  at its results. Its first score is reported as well as its last.
- `heldout.jsonl` is run once, after tuning has stopped. Nothing is changed after it.

| # | Gate | Pass mark (held-out set) |
|---|---|---|
| 1 | Routing | at least 27 of 30 routed as expected |
| 2 | Routing, worst class | no class (direct, kb, web) below 8 of 10 |
| 3 | Retrieval | for at least 9 of the 10 kb queries, the top chunk is from the expected document and is at or above the threshold |
| 4 | Threshold | at least 18 of the 20 other queries have no chunk at or above the threshold |
| 5 | Answers from the knowledge base | at least 8 of the 10 kb answers contain the expected fact |
| 6 | Links | zero web addresses in any answer that were not in the search results (the code removes them; this counts what is left) |

Reported without a pass mark, because they depend on the machine and on the network:
time to a direct reply, time to a knowledge-base answer, how many web queries returned results,
and how many invented links the model wrote before they were removed.
