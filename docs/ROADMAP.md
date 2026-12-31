# Scout Roadmap

The public view of where the project is. Status here reflects what actually
works at the current commit, not what is planned.

**Legend:** ✅ done · 🚧 in progress · ⬜ not started

## M0: Project skeleton ✅
Repo layout, the `uv` project, ruff, mypy, pytest, CI, and a Docker Compose
Postgres 17 image carrying Brindle (pinned) and pgvector.
*Exit: `docker compose up` works, both extensions load, CI green.* **Met.** Both
extensions load in one database, and the pushdown contract tests assert that
`EXPLAIN` shows `Index Cond` rather than a post-scan `Filter` for every supported
predicate shape.

## M1: Data loaded and indexed ✅
Load, embed, and index the London Inside Airbnb snapshot, with the privacy rules
enforced and tested. **In:** the schema, the migration runner (`scout data
migrate`), `scout data load`, which drops host and reviewer identity while
parsing instead of nulling it afterwards, the amenity columns, the document
template, `scout data embed`, `scout data index`, which builds the Brindle
index and the pgvector baseline and checks `Index Cond` on the real table, and
`scripts/measure_index.py`, which measures what that index costs to search.
*Exit: every listing is embedded, the Brindle index builds, `EXPLAIN` shows
`Index Cond`, and cold and warm latency and backend memory are measured.* **Met.**
The measurements are in `docs/DEVELOPMENT.md` § 5.

## M2: Parse and Retrieve ✅ *(priority)*
Natural language becomes validated filters, and those filters become a filtered
vector search with a trace you can read. **In:** the LLM boundary, which holds the
backend protocol, the Anthropic client with its cacheable prefix, the
deterministic fake, and usage and cost accounting, together with the
filter-to-SQL mapping, the Parse node, and the search path both modes use, plus
the explicit graph behind `scout ask`, with a readable trace and a documented
`--json` shape, and an end-to-end test that runs the whole graph on a synthetic database
with Claude faked, and real Parse answers recorded once and replayed on every
push. On 2026-12-03 five `scout ask` queries ran on the London index with the
real Parse call: each returned filtered results, and a one-off check found none
of the 425 candidates breaking the price, guest-count, bedroom or neighbourhood
filter Parse had set. The milestone's review gate was done on 2026-12-25. Every
quick start step up to the paid query ran from a fresh clone, on one listing in 15,
except the optional measurement, which needs an idle machine and ran on the full
index that day. Six queries then ran on the London index with recorded answers from
the real model, and all 532 listings they returned met conditions written separately
from the request. On selective filters a search missed some matching listings: 70 of 74
and 62 of 70 came back. Since 2026-12-26 a search that comes back short checks every
listing, so this no longer happens to one. The evaluation measures the index by itself.
*Exit: `scout ask` returns filtered results from Brindle for a real query.* **Met.**

## M3: Agent tool loop 🚧 *(priority)*
This is the agentic part. Claude is given five tools, which are search, count
matches, field stats, listing detail and reviews, and it chooses which to call
next, including whether to search again with different filters. The limits that
fence it are enforced in code rather than stated in the prompt. The hardcoded
search-then-relax path stays behind `--mode fixed` as the baseline it gets
measured against. **In:** the tools, the loop and its limits, the baseline, and both
behind `scout ask` with a trace that shows every step. On 2026-12-25 an
over-constrained query ran once in each mode on the London index with the real model,
and the agent denied changing a filter that it had changed. On 2026-12-26 it ran again
and did what the exit below asks for (`docs/FIRST_RUNS.md`).
*Exit: an over-constrained query shows the agent checking counts, changing its
filters for a stated reason, and ending with results. `--mode fixed` still runs.*

## M3.5: Tracing and cost 🚧
Every run records each step with its latency, tokens, and dollars, stored in
Postgres and as a JSONL file. `scout trace <run_id>` and `scout runs` read them
back. **In already:** `scout ask` prints what the query cost, and a test proves that the
per-query ceiling stops the loop. **Not in:** storing anything.
*Exit: traces are stored and replayable, and a test proves the per-query cost
ceiling stops a loop.*

## M4: Answer 🚧
Ranking, review citations, and transparency about what was relaxed and what could
not be satisfied. **In:** the Answer node, at the end of both modes. **Not in:** any
measure of whether its answers are good.
*Exit: answers cite only fetched listings and reviews, and contain no personal
names.*

## M5: Evaluation 🚧
The numbers. Parse accuracy, retrieval quality against pgvector and exact search,
how the agent actually behaves, including tool calls per query and how runs end,
and whether letting the model choose tools beats the hardcoded path on quality,
latency and dollars. **In:** the 75 queries with their expected filters, exact
search as the reference, `scout eval check` and `scout eval label`, relevance labels:
mine for 10 queries and Claude's for 61, and `scout eval retrieval`, which compares Brindle,
pgvector and exact search, with [its first result](RETRIEVAL_RESULTS.md). **Not in:** the same on
their newest versions, every other metric, and the report.
*Exit: one command produces the full report from a single run, in both modes.*

## M6: Stretch ⬜
A web UI, a hosted demo behind hard spending guardrails, and a learned reranker
evaluated against plain vector ranking. None of it starts before M5 is done.

---

Scope, including what is deliberately **out** of scope, is fixed in the build
spec. The notable exclusions are that no prebuilt agent helper is used, because
the tool loop is written out explicitly, that reviews are not indexed as their own
rows in v1, and that nothing in this repository changes Brindle.
