# Scout

[![CI](https://github.com/adriendinzey/Scout/actions/workflows/ci.yml/badge.svg)](https://github.com/adriendinzey/Scout/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Agentic search over short-term rental listings, built as a LangGraph workflow. Scout parses a natural-language query into structured filters, and then lets Claude drive the search itself by counting matches, checking what a field contains, and searching again with different filters when the first attempt comes back thin.

I built it with AI assistance (Claude Code). It is a work in progress: nothing writes an answer yet, and it has not been evaluated.

A query looks like this:

> *"quiet place near the water for two, under £200 a night, good for working remotely, well reviewed"*

Scout turns that into structured filters plus a semantic query, and hands both to an agent with five tools over a filter-aware vector index. The agent chooses what to do next. It can count how many listings match before spending a search, look up the median price in a neighbourhood before moving a price ceiling, search, read a listing, or pull its reviews. The design constrains the agent in code rather than in the prompt, through a tool-call budget, a search budget, a cost ceiling, and a floor on group size that it cannot cross. A last step, not built yet, will write a short answer that cites the listings and guest reviews used, and states what could not be satisfied.

> **Status: `scout ask` runs the agent. It has run twice on the real model, its summary of the first run was partly wrong, and nothing writes an answer yet.** The model parses the request, then chooses which tool to call, inside limits the code enforces, and `scout ask` prints every step, why it stopped, what it cost and the listings it found. `--mode fixed` runs the hardcoded baseline instead. The [first real runs](#the-first-real-runs) show what the agent got right and wrong. There is no Answer node, so a run ends with a list of listings and not with a written recommendation. The [What works today](#what-works-today) section lists everything that is built. Nothing else in this README is claimed as working, and the [Evaluation](#evaluation) section stays empty until the numbers come from a real run. Milestones are tracked in [docs/ROADMAP.md](docs/ROADMAP.md).

---

## What works today

This is the state of `main` on 2026-12-26. Anything that is not ticked here is a design note, not a claim.

| Component | State | Asserted by |
|---|---|---|
| Postgres 17 in one image with [Brindle](https://github.com/adriendinzey/Brindle) (pinned `025b1315`) and pgvector 0.8.0, plus `scout doctor` to confirm it | ✅ | `docker compose up -d --wait` and `uv run scout doctor`. This is a recorded run and not a test: the one test that runs `scout doctor` replaces its database check |
| Filter pushdown, the premise of the whole project. `EXPLAIN` shows `Index Cond` rather than a post-scan `Filter` for every supported predicate shape, `ef_search` bounds a ranked scan, and NULL satisfies no comparison | ✅ | `tests/integration/test_brindle_pushdown.py` |
| The schema, the lookup tables, and the migration runner. `scout data migrate` applies migrations `0001` through `0004` | ✅ | `tests/integration/test_schema.py`, `tests/unit/test_migrate.py` |
| `scout data load`, which streams both CSVs into PostgreSQL. It drops host and reviewer identity during parsing into rows that have no field to hold it, caps the reviews kept per listing, replaces rather than duplicates on a reload, and refuses to run unless it is given the snapshot's release date | ✅ The London `2026-06-19` snapshot loads to 92,633 listings and 291,004 reviews, every listing gets its `doc_text`. The load leaves `embedding` empty, for `scout data embed` to fill | `tests/unit/test_load.py`, `tests/unit/test_parsers.py`, `tests/integration/test_load.py` |
| Typed settings, including the validator that refuses a candidate pool larger than `ef_search`, together with cost accounting that covers prompt-cache and Batch rates | ✅ | `tests/unit/test_config.py`, `tests/unit/test_pricing.py` |
| The `Filters` model and the filter-to-SQL mapping. It composes parameterized filtered-vector queries, fans out disjunctions up to a cap, and reports both the post-filters it fell back to and the filters that exclude NULLs | ✅ Every search and count goes through it | `tests/unit/test_filters_to_sql.py` |
| The LLM boundary. It holds the backend protocol, the Anthropic client with its cacheable prefix, a deterministic fake that can script a whole tool-use conversation, and per-run token and dollar totals held in memory | ✅ | `tests/unit/test_backend.py`, `test_fake_backend.py`, `test_anthropic_backend.py`, `test_usage.py` |
| Amenity grouping and the 13 indexed amenity boolean columns. `scout data amenities` ranks every amenity group over the loaded data and `--backfill` derives the columns from each listing's amenity list; every load derives them too | ✅ The London snapshot has 8,735 distinct spellings. Scout defines 21 amenity groups, and most spellings belong to none of them. 13 groups earned an index key column (30 of the 32 PostgreSQL allows), and those cover 141 spellings | `tests/unit/test_amenities.py`, `tests/integration/test_amenities.py`, `tests/integration/test_schema.py` |
| The Parse node. One schema-validated call, grounded in the vocabulary the database actually holds, turns a request into `Filters`, a semantic query, and the asks no filter can express. A name outside that vocabulary is reported and never reaches SQL. An invalid answer is retried once and then raises, rather than falling back to empty filters | ✅ Twenty-one real answers are recorded and replayed on every push. Every filter is right on all 21, and 19 met their whole expectation, including all 8 the prompt was not adjusted for. The other two are listed as known misses. All 21 use a small hand-written vocabulary, not London's, and come from the fifth recording: the two before it met 20 and 18, so a difference of one or two may be chance | `tests/unit/test_parse_node.py`, `tests/unit/test_parse_regression.py`, `tests/integration/test_parse_grounding.py` |
| The document template and the name scrubber. `build_doc_text` turns a listing and its newest reviews into the exact text to embed, within a word-piece budget sized to the embedding model, and `scrub_personal_names` removes probable names from review text first. Every load writes the documents; `scout data docs` rebuilds them and `scout data show-doc` prints one | ✅ On the London snapshot, 98% of documents fit the model's 256 word pieces whole, and the other 2% lose a median of 6 trailing review words. The scrubber removes 96.5% of host-name mentions at about 80% precision. Both are measured in `docs/ARCHITECTURE.md` § 6 and `docs/DATA.md` § 4 | `tests/unit/test_document.py`, `tests/unit/test_scrubber.py`, `tests/unit/test_privacy_audit.py`, `tests/integration/test_load.py` |
| `scout data embed`, which encodes every listing's `doc_text` into a normalized 384-dimensional `all-MiniLM-L6-v2` vector on CPU, in batches that each commit on their own, so an interrupt loses at most one batch and a re-run resumes from the listings still without a vector. Every vector is checked for its dimension and a unit norm before it is stored. A batch is claimed with `FOR UPDATE SKIP LOCKED`, so a vector always matches the document it came from and overlapping runs never encode the same listing. The command exits non-zero unless every listing ends with a vector | ✅ All 92,633 London listings are embedded, every vector with 384 dimensions and a norm of 1.000000. The run was interrupted once after 90 seconds and resumed. The resumed run embedded 88,281 listings in 28m45s at 51.2 listings/s on 8 CPU cores, with a peak RSS of 1.4 GB | `tests/unit/test_embed.py`, `tests/integration/test_embed.py` |
| `scout data index`, which builds the Brindle index Scout searches and the pgvector HNSW baseline over the same vectors with the same `m = 16, ef_construction = 64`. Every filter is a key column, so a `WHERE` is pushed into the index. The build refuses, before anything is built, a listing with no embedding, a vector of the wrong width, amenity columns that disagree with the code, or more than 32 key columns. It records each build in `index_builds`, then explains a filtered query on the real table and exits non-zero unless the filter shows as `Index Cond` | ✅ On the London snapshot, the 30-column Brindle index built in 5m25s to 5m59s over six builds, at 183.7 MiB. The pgvector baseline built in 41s to 46s, at 180.8 MiB. Both builds were single-threaded on 8 cores. `EXPLAIN` of `price_gbp < 200 AND accommodates >= 2` on the real table shows `Index Cond` on `listings_embedding_brindle` | `tests/unit/test_index.py`, `tests/integration/test_index_build.py` |
| What that index costs to search, measured on the real data by `scripts/measure_index.py`. Each timed search records how many index pages it read, so a search that had to decode the index cannot be reported as warm, and the script refuses to record timings while other work uses more than half a core | ✅ On the London `2026-06-19` snapshot, 92,633 listings, with 100 rows asked for at `ef_search` 100: a **cold** search, the first on a connection, takes 156 ms at the median and 210 ms at p95 (n = 40). A **warm** one takes 4.3 ms and 10.6 ms (n = 200). Each connection that searches holds its own decoded copy, 198 MiB, about 16% more per listing than predicted, mainly because the prediction left out the filter columns. The copy counts as 204 MiB against Brindle's 256 MiB cache limit, so it fits, and would stop fitting at about 116,000 listings. The connection pool stays at 4. With 2 GB set aside for an index rebuild, the 4 GB database container has memory for 5. These describe the pinned Brindle, and newer versions store the index differently. They are the search alone, with the text already embedded: every `scout ask` starts cold, and in the three runs on the real model its first search took 317 to 869 ms in all | `tests/unit/test_measure.py`, `tests/integration/test_measure_index.py`. The figures are a recorded run, in [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) § 5 with its manifest |
| The search path both modes share. It embeds the semantic query, runs one filtered vector search per disjunction branch on a long-lived connection pool with `brindle.ef_search` set inside each search's transaction, merges by distance, and records each attempt: the filters, every branch's real row count and latency, and every condition applied after the scan. A database error raises and is never reported as no results, no single statement may outlast the query's time budget, a search refuses a table without the Brindle index (checked again on every attempt, under a lock), and each attempt records whether it ran cold. A filter bound on a `float4` column no longer drops the listings exactly on it: "rating 4.7 or above" had been missing all 577 London listings rated 4.70 | ✅ Both modes call it, through the `search_listings` tool. On the London index every filter it pushes down showed as `Index Cond`, including on a search matching 11 listings. Over three runs the first search took 227, 249 and 284 ms in the database and its warm repeat 7 ms. When the index returns fewer listings than asked for, every listing is checked, so a short result is all that match, unless the query's time runs out first, which the trace says. On London the index alone found 4 of 8 on average for one strict filter, and the check found all 8 in about 60 ms ([details](docs/ARCHITECTURE.md#4-retrieval)). These are recorded runs, not the evaluation | `tests/unit/test_retrieve.py`, `test_pool.py`, `test_filters_to_sql.py`, `tests/integration/test_retrieve.py` |
| The LangGraph wiring and `scout ask`. One explicit `StateGraph` for each mode, `START → parse → agent → END` and `START → parse → retrieve → check`, which loosens a filter and searches again or ends, with no prebuilt agent helper anywhere. `--mode` picks one, and `--no-relax` narrows fixed mode to a single search. The trace shows every tool call with what it changed from the request, what came back and how long it took, then why the run stopped in plain words, which of the request's filters the listings may not meet, and what Parse and the agent each cost. It also says when a result is weaker than it looks: listings excluded for a missing value, a search that stopped at its limit, or an index that fell short, after which every listing was checked. `--json` prints a documented, versioned shape, and `scout graph --mermaid` the diagrams below. A graph that does not end when it should is an error, never a short result. A run that cannot complete exits non-zero with the reason, and an empty result exits 0, because it is a result | ✅ On 2026-12-25 one over-constrained request ran in both modes on the London index through the unmodified command, **with every model answer written by a script**, so what it shows is the tools, the index and the trace, not the model's choices. It asked for five things that no listing meets together. The baseline took 17 tool calls and 0.9 to 1.4 s over several runs. In it, a search returned none of the 2 listings an exact count had just found. That was before short searches checked every listing: one now returns both. The older runs with the real Parse call came before the modes: on 2026-12-03 five queries ran on the London index for $0.0011 in total, and a one-off check of the 425 candidates found none that broke the price, guest-count, bedroom or neighbourhood filter Parse had set. Each command is a new process, so its first search runs cold, and 5 to 7 s of startup loads the embedding model first, at about 1 GB peak RSS. "Instant book" matches nothing, because the snapshot publishes no `instant_bookable` values. These are recorded runs, not the evaluation | `tests/unit/test_graph_build.py`, `test_trace.py`, `test_cli_ask.py`, `tests/integration/test_modes.py`, `test_graph_end_to_end.py` |
| The five tools the agent chooses between: `search_listings`, `count_matches`, `field_stats`, `get_listing` and `get_reviews`. Each validates its arguments against a Pydantic model whose JSON schema is generated, not written, and takes filters by name in the vocabulary Parse uses. A mistake the model can correct, such as an invented neighbourhood, a field off `field_stats`' allowlist or a filter set that fits fewer guests than the request, comes back as a structured refusal with a closed set of codes. A database failure raises, and is never an empty result. `count_matches` counts exactly what a search with the same filters would rank, review text goes through the same scrubber as the embedding, and a listing's host-written description is not shown | ✅ Both modes call them. On the London index, for four filter sets including a disjunction past the fan-out cap, `count_matches` returned exactly the number of listings the search's own statements match when run with no limit (955, 41,975, 15,076 and 3,376). Over two runs, the first count took 71 and 813 ms, and every later one 40 to 45 ms. The index alone returned 15 of the 20 rows that capped search asked for while 15,076 match, which is why a search that comes back short now checks every listing. The five tool definitions come to about 12,300 characters. These are recorded runs, not the evaluation | `tests/unit/test_tool_inputs.py`, `test_tool_schemas.py`, `test_tool_results.py`, `tests/integration/test_tools.py` |
| The agent loop and the limits it runs inside. A hand-written tool-use conversation in which the model picks the next tool, and pure functions decide what it may do: 10 tool calls, 4 searches, a cost ceiling and a wall clock that both include Parse, and no identical call run twice. Whichever way a run ends, it hands on every listing found, the reason it stopped, and which of the request's filters those listings may not meet. A failing database or API raises instead, unless it looks like the clock running out | ✅ Tested with a scripted model, and against a real database made of synthetic rows. Each limit was removed in turn and a test failed each time. `scout ask` runs it by default. It has run [twice on the real model](#the-first-real-runs), and stopped by itself inside every limit both times | `tests/unit/test_agent_limits.py`, `test_agent_loop.py`, `tests/integration/test_tools.py` |
| The hardcoded baseline the agent is measured against. It searches, and while fewer than five listings come back it loosens one filter by rule and searches again, at most three times. It calls the same tools as the agent, never loosens the group size, never loosens the same constraint twice running (each amenity is one), and records what it changed, from what and to what. It runs on the agent's clock, and however it ends it hands on every listing found, why it stopped, and which of the request's filters those listings may not meet. No model is called after Parse | ✅ `scout ask --mode fixed` runs it | `tests/unit/test_relaxation_rules.py`, `test_fixed_mode.py`, `tests/integration/test_fixed_mode.py` |
| The run store, `scout trace`, `scout runs`, and saving what each run cost. `scout ask` already prints it | ⬜ M3.5 | Nothing yet: no run is stored |
| Ranking, and the reviews an answer may quote. Every listing a run found, from however many searches, is measured against the request itself and put in one order: listings that meet the request's filters, then the closer, then the better rated, with a rating weighed by how many reviews it rests on. Up to three of each listing's newest reviews come with it, after the best-effort name scrubber. A failed read raises and is never a shorter list. No model is involved | ✅ Nothing calls it yet: the Answer node will. On the London index, a search for four guests under £60 followed by one with no ceiling gathered 200 listings, and the five closest all broke the ceiling or had no price. The ranking put the 100 that met it first. That called the search code directly, because a `scout ask` run finds at most 80. This is a recorded run, not the evaluation, which has yet to say whether the order helps | `tests/unit/test_ranking.py`, `test_evidence.py`, `tests/integration/test_tools.py` |
| The Answer node and its citations | ⬜ M4 | Nothing yet |
| The eval set and the labeling command. 75 queries, each with the filters it should parse to and the asks that must be reported as unsupported. `scout eval check` compares them with the loaded database. `scout eval label` shows a person the nearest listings that match a query's filters, found by exact search, which refuses to answer from an index, without their rank or distance, and saves each judgement as it is given | ✅ On the London snapshot all 75 queries use names the database holds, and the 8 written to have few matches have one to four. **Judging has only begun, and nothing has been scored.** By 2026-12-26 I had judged 48 listings, for 5 of the 75 queries. Claude drafted the queries, and no person has reviewed the whole set; see [docs/EVALUATION.md](docs/EVALUATION.md) § 2 | `tests/unit/test_eval_queries.py`, `test_eval_labels.py`, `tests/integration/test_evaluation.py` |
| The evaluation metrics and report, and every number in the [Evaluation](#evaluation) section | ⬜ M5 | Nothing yet |

2,575 tests pass in total, made up of 2,227 unit tests and 348 integration tests against the Compose database. Two more unit tests are expected failures, kept visible on purpose: of 21 hand-written queries recorded against the real model, 19 met their expectation. The other two get every filter right but miss on the words they rank by: one repeats "six", and one drops the British Museum. The prompt was not adjusted for eight of the 21, and all 8 met theirs ([details](docs/EVALUATION.md#prompt-regression-runs-in-ci)). Both `ruff` and `mypy --strict` are clean. The commands that are not implemented exit non-zero and name the milestone they land in, rather than printing nothing and returning 0.

## Why this exists

The retrieval step runs on [Brindle](https://github.com/adriendinzey/Brindle), a PostgreSQL vector-search extension I also built with AI assistance, meant to keep recall high when a SQL predicate has to hold at the same time. Scout is Brindle's real workload. That means filtered vector search over real listings instead of over synthetic benchmarks.

That makes the central question measurable. Does pushing the predicate into the index actually beat filtering after the fact? Scout is built to answer that, against pgvector baselines and exact search on the same rows. **The comparison has not been run yet.** When it is, the losses will be published beside the wins.

One weakness is known already. When very few listings match, the pinned index often misses half or more of them: over London it found 4 of 8 on average for one strict filter, and usually none of 1 for another. So a search that comes back short checks every listing, which took about 50 to 60 ms in those cases ([details](docs/ARCHITECTURE.md#4-retrieval)).

## The agent loop

> `scout ask` runs this. The five tools, the loop and every limit below are tested with a scripted model. The agent has [run twice](#the-first-real-runs) on the real one. Nothing writes an answer yet.

What makes this agentic is not that an LLM is involved, but that the model chooses the next action while the code decides what is permissible. This is a sketch of what happens **inside the `agent` node**, drawn by hand:

```mermaid
flowchart LR
    IN([from parse:<br/>filters + semantic query]) --> model{the model<br/>which tool next?}
    model -->|a tool call| limits{the code<br/>within the limits?}
    limits -->|yes| tools[search_listings · count_matches<br/>field_stats · get_listing · get_reviews]
    tools -->|the result| model
    model -->|done| OUT([listings, why it stopped,<br/>what may not be met])
    limits -->|no| OUT
```

The graph around it is a LangGraph `StateGraph`. This diagram is printed from the compiled graph, and a test fails if it goes stale:

<!-- Printed by `scout graph --mermaid --mode agent`. Do not edit by hand. -->
```mermaid
graph TD;
	__start__ --> parse;
	parse --> agent;
	agent --> __end__;
```

It shows no loop because the tool loop is code inside one node, not edges between several.

Parse is deliberately not agentic. It makes one grounded, schema-validated call, though the model can still read the same words differently from one run to the next. Keeping it to one validated call means that the agent starts from checked filters, and that the expensive grounding block stays cacheable.

The nodes and edges are named and wired by hand, and so is the tool loop inside the agent node. There is no `create_react_agent` and no other prebuilt agent helper anywhere in the project. The control flow and the budgets are the part of this worth showing, and a prebuilt agent would hide both.

The model decides which tool to call, with which arguments, when to search again with different filters, when it has enough, and how to explain why it searched as it did.

The code decides what the model is allowed to do:

| Limit | Behaviour |
|---|---|
| 10 tool calls per query, and 4 searches | The first call past either budget ends the run, whether or not the model is finished. After its tenth call it still gets one turn to close |
| A floor on group size | Any filter set that lowers the parsed `min_accommodates`, or leaves it out, is rejected with a structured error, because a listing that cannot fit the party is not a useful result. The tools enforce it, so both modes meet it |
| No repeated calls | An identical call with identical arguments returns the cached result, and the repeat is recorded |
| A per-query cost ceiling | The cost is priced from the token counts the API reports while the loop runs |
| A 60-second wall clock | No step starts once the clock has expired, and the time left is set as a limit on each model call and database statement. A run can still end late, and a database connection that goes silent is not bounded at all ([details](docs/ARCHITECTURE.md#the-limits)). The trace says that time ran out |
| A stated ending | However the loop stops, the run says why, and which of the request's filters its listings may not meet. The code works both out, not the model |

Each of these limits is enforced in code and has a test that fails if it is removed. A limit that lives only in the prompt is a suggestion.

### The baseline, `--mode fixed`

`--mode fixed` is the hardcoded path. It searches, and if fewer than five results come back it loosens one filter by rule and searches again, at most three times. The rule is to loosen whichever filter opens up the most listings, but to give up the area, the kind of place or the length of stay only when no other permitted move would help. It exists so that the question of whether letting the model choose tools beats a hardcoded path can be answered with measurements instead of argument. `--no-relax` narrows it to a single search, as the control for whether looping helps at all. Its loop is made of edges, so its diagram, printed the same way, shows it:

<!-- Printed by `scout graph --mermaid --mode fixed`. Do not edit by hand. -->
```mermaid
graph TD;
	__start__ --> parse;
	check -. &nbsp;answer&nbsp; .-> __end__;
	check -. &nbsp;relax&nbsp; .-> retrieve;
	parse --> retrieve;
	retrieve --> check;
```

Both modes share the tools, the 20-row cap on a search, the group-size floor, the clock and the shape of the record. What differs is the decision, and the budgets: the baseline is exempt from the 10-tool-call budget, the search budget and the cost ceiling, and on a thin request its counts alone have a median of 10. By default it gets the same 4 searches as the agent. If `fixed` wins on quality and costs less, then this README will say so.

### The first real runs

This is the agent on the real model and the real London index, on 2026-12-26. It is what `scout ask --redact` prints, made through a small script that calls the same code, saves every form of the output, and lowers the cost ceiling to $0.03. Redaction leaves out what the agent wrote after reading listing titles. The eight listings are cut as well, because this repository holds no listing data.

```
Query:       3-bed in Hackney under £60 a night, 5-star, good for working remotely
Mode:        agent (Claude chooses each step)
Parsed:      neighbourhoods=[Hackney], max_price=£60, min_bedrooms=3, min_rating=5
Search text: "good for working remotely"
Suggested:   Dedicated workspace. Hinted at and not asked for, so not required

 #  Tool             Filters, compared with the request               Came back                 Took
 1  count_matches    as asked                                         1 match                 244 ms
 2  count_matches    without min_rating                               8 matches                43 ms
 3  search_listings  as asked                                         1 listing               869 ms
                     cold: the first search on this connection, which loads the index
                     the index found only 0, so every searchable listing was checked, which found
                       all 1
                     leaves out listings that do not state their bedrooms, price or rating
 4  search_listings  without min_rating                               8 listings (limit)      221 ms
                     the index found only 7, so every searchable listing was checked, which found
                       the closest 8
                     leaves out listings that do not state their bedrooms or price
 5  count_matches    plus amenities [Dedicated workspace], without    3 matches                41 ms
                     min_rating

Stopped:     the agent decided it was done (finished)
Searched:    each compared with the request, not with the search before
             step 3, as asked: 1 listing
             step 4, without min_rating: 8 listings (limit)
Agent says:  (explanation removed)
Results:     8 listings, closest first. A search stopped at its limit of 8, so more may match.
Not met:     min_rating=5. The search loosened these, so some listings here may not meet them

Took:        9.7 s: parse 1.7 s, 5 tool calls 1.4 s (2 of them searches), and the rest waiting for
             the agent to choose
Cost:        $0.00296 for 5 model calls: 1 to parse ($0.00073), 4 by the agent ($0.00223)
Tokens:      5,601 input, 11,595 written to the cache, 19,983 read from the cache, 1,501 output
Startup:     6.5 s before that, loading the embedding model and connecting to the database
```

The request is hard on purpose: one listing in 92,633 meets it. The agent counted before it searched, saw that the rating excluded seven of the eight that met everything else, and dropped only that filter. These are its closing words, quoted after a check that they name no listing or host, with one listing's details cut:

> "Only one Hackney listing meets all of your filters […]. Dropping the 5-star floor gives eight listings, all under £60 with 3 or more bedrooms, but most are unrated or have few reviews, so the rating floor was what removed nearly all of them. Adding a dedicated workspace leaves three of those eight, which is a useful bonus but not a requirement."

Every claim in it was checked against the saved results and exact counts, and was true. **True is not the same as useful.** Seven of the eight are private rooms for one guest, in homes with three or more bedrooms, which is probably not what "3-bed" meant. The agent did not say so, although its instructions ask it to say when what it found does not really suit the request. The cut part describes a single listing, although its instructions say "Do not name or list the listings".

The index by itself missed that one listing. Checking every listing found it ([why](docs/ARCHITECTURE.md#4-retrieval)).

**The run before this one went wrong**, on the same request the day before. The agent said that no listing met the request when one did, that it had not loosened the rating when it had, and that Scout cannot filter on a workspace when it can. Four things changed in between. A search that comes back short checks every listing. Each search result tells the agent which of the request's filters it let go. The agent is told which amenities a request hints at. And its instructions were rewritten to rule out each of these mistakes, so part of the improvement may be that it was told not to make them. One run without them does not show that they are gone. The evaluation has to.

| Same request, one run each, startup of 5 to 7 s not counted | Agent, 2026-12-25 | Agent, 2026-12-26 | Fixed, 2026-12-25 |
|---|---|---|---|
| Tool calls, and searches among them | 6, 2 | 5, 2 | 11, 3 |
| Filters given up | The rating | The rating | Hackney, and one bedroom |
| Listings returned | 5 | 8 | 20 |
| Entire homes among them | 0 | 1 | 7 |
| Time | 13.1 s | 9.7 s | 2.2 s |
| Cost | $0.00329 | $0.00296 | $0.00016 |

Fixed mode's cost is not like for like: its run read Parse's prompt from the cache, and both agent runs paid about $0.0006 to write it there. It has not run on the real model since the search changed. Parse is not consistent either: over these runs it read "5-star" as a rating of at least 4.5 once and 5 twice.

## What it costs to run

By default one `scout ask` query can make up to 12 calls to Claude: one to parse the request, and up to 11 as the agent chooses its steps, one for each of its 10 tool calls and one to finish. A rejected parse is retried once, which makes 13. The agent stops once the query has cost $0.10. `--mode fixed` makes the Parse call and no other. The Answer will add one more when it is built. The only code that can reach the API is the boundary in `src/scout/llm/`. You supply your own `ANTHROPIC_API_KEY`, which is read from the environment and never committed, so running Scout costs whoever runs it rather than the author.

Four measures keep that cost down, and three of them are already implemented:

| Measure | State | Detail |
|---|---|---|
| Prompt caching | ✅ measured for Parse and the agent | The stable prefix is the grounding block together with the tool definitions, and it is byte-identical on every query, effort level included, with a test for it. The cache breakpoint is set at the boundary, and cache reads and writes are counted and priced. A cached prefix bills at 0.1×, but only once it clears the model's minimum cacheable length. That minimum is 512 tokens on `claude-haiku-5-5`, the default parse model. On the London snapshot Parse's prefix was 4,934 tokens on 2026-12-26. It was 3,790 when the figures that follow were measured. Over five real searches in a row on 2026-12-03, the first wrote it to the cache and the other four read all of it back. Those four calls cost $0.00013 to $0.00017 each, against $0.00057 for the first. The agent's prefix caches too: in both real runs every turn after the first read all of it back |
| A per-query ceiling | ✅ in the agent loop | `SCOUT_MAX_QUERY_COST_USD` defaults to $0.10. The loop checks it against the real token counts, Parse's included, before every model turn and every tool call, and stops with what it has already found. The agent's priced spend can pass it by the one turn that crossed it. Parse's second attempt is not checked first, and a call that timed out may have been billed without being priced |
| The Batch API | ⬜ M5 | The half-price rates are in the cost model already, but the evaluation harness that submits the batches is still to come |
| A backend switch | ✅ | `SCOUT_LLM_BACKEND=fake` is the default, and it returns scripted tool-use conversations without touching the network, so development and CI cost nothing. The unit suite also blocks socket access, so no unit test can reach the real API, and CI has no key |

Parse and the agent, and the answer when it is built, default to Claude Haiku 5.5, at $0.10 per million input tokens and $0.50 per million output tokens (prices checked 2026-12-01). A call whose prompt is over 100,000 tokens is billed at five times those rates, and Scout prices it that way, though Parse's prompt is about 5% of that length. Haiku 5.5 thinks before it answers unless it is told not to, and its thinking is billed as output, so Parse asks it for `low` effort. The agent, which has to reason about what to loosen, asks for `medium`.

Parse's five real searches cost $0.0011 in total. The prompt and the answer have grown since, and one parse on 2026-12-24 that read nothing from the cache cost $0.0009. The agent's two real queries cost $0.00329 and $0.00296, Parse included. `scout ask` prints the cost of every run, with Parse's share apart from the agent's. The real figure for each mode comes from the evaluation run.

Scout needs Claude API credits.

## Quick start

These steps work today:

```bash
# 1. Database: Postgres 17 with Brindle (pinned) and pgvector in one image.
#    The first build compiles Brindle from source and takes a few minutes.
docker compose up -d --wait

# 2. Python environment. The extras pull in torch, which embedding (step 8), the
#    measurement (step 10) and `scout ask` need. A plain `uv sync` does for the rest.
uv sync --all-extras
cp .env.example .env      # This ships SCOUT_LLM_BACKEND=fake and an empty key,
                          # so a fresh copy cannot spend money.

# 3. Check the database, the extensions, and the configuration.
uv run scout doctor

# 4. Create the schema.
uv run scout data migrate

# 5. Load the snapshot. See "Getting the data" below, because Scout does not
#    download it for you. SCOUT_SNAPSHOT_DATE is required, since listing ids
#    are not stable between releases.
uv run scout data load

# 6. Derive the indexed amenity booleans, and see how the amenity groups rank.
#    `scout data load` already derives them; this recomputes them on demand,
#    and with no flag it just prints the ranking.
uv run scout data amenities --report

# 7. Read the text Scout will embed for a listing. `scout data load` already
#    builds every document; `scout data docs` rebuilds them on demand.
uv run scout data show-doc 1

# 8. Embed every listing. Needs the extras from step 2. About 30 minutes on
#    8 CPU cores; interrupt it and run it again to resume.
uv run scout data embed

# 9. Build the Brindle index and the pgvector baseline. About 6 minutes:
#    Brindle's build is single-threaded. It refuses to start while any listing
#    lacks an embedding.
uv run scout data index

# 10. Optional: measure what the index costs to search. Needs an idle machine.
uv run python scripts/measure_index.py

# 11. Run the tests. The integration tests need the database from step 1.
uv run pytest
```

Then search. `scout ask` needs the `embed` extra and the real model, so it refuses to run on the default fake backend. **Every query is paid for.** In agent mode it makes one call to Claude to parse the request (two if the first answer fails validation) and up to 11 more as the agent searches, and stops once it has cost $0.10. In fixed mode it makes only the Parse call:

```bash
# 12. Parse the query, let the agent search, and print every step and the listings found.
SCOUT_LLM_BACKEND=anthropic uv run scout ask "quiet place near the water for two, under £200, good for working remotely"

# The same request with hardcoded rules choosing the steps, or with one search and no more.
SCOUT_LLM_BACKEND=anthropic uv run scout ask "3-bed in Hackney under £60 a night, 5-star" --mode fixed
SCOUT_LLM_BACKEND=anthropic uv run scout ask "3-bed in Hackney under £60 a night, 5-star" --mode fixed --no-relax

# A run as JSON, in the shape documented in docs/ARCHITECTURE.md § 7.
SCOUT_LLM_BACKEND=anthropic uv run scout ask "somewhere near the water with a workspace" --json

# Before pasting either into a public issue or PR: no listing names or ids, and none of the
# agent's own words.
SCOUT_LLM_BACKEND=anthropic uv run scout ask "somewhere near the water with a workspace" --json --redact
```

`scout graph --mermaid` prints the diagrams above and needs no database and no key. The remaining commands and flags are specified but not implemented. Each one exits 2 and names the milestone it lands in:

```bash
uv run scout ask "3-bed in Hackney under £60 a night, 5-star" --trace   # step table: M3.5

# Stored runs. These become replayable in M3.5.
uv run scout runs --last 20
uv run scout trace <run_id>
```

### Getting the data

Scout uses [Inside Airbnb](https://insideairbnb.com/get-the-data/) listings and reviews for London. You download them yourself, once, and then point `.env` at the local files. Nothing in Scout fetches from Inside Airbnb at runtime, and that is deliberate. Full instructions, along with the privacy rules Scout applies at load time, are in [docs/DATA.md](docs/DATA.md).

## Evaluation

> This section gets filled in from a single named run once M5 lands, and it stays empty until then.

| Item | Value |
|---|---|
| City and snapshot | London, _(date TBD)_ |
| Listings indexed | _TBD_ |
| Brindle commit | [`025b131`](https://github.com/adriendinzey/Brindle/commit/025b1315f40a1384695d81ff846bfc8c104c5aea) |
| Embedding model | `all-MiniLM-L6-v2` (384d, normalized) |

The report will cover four groups of metrics.

- **Parse.** Per-field filter accuracy, the invalid-JSON rate, and the hallucinated-column rate.
- **Retrieval.** Recall@10 against exact search, precision@5 against hand labels, and p50 and p95 latency reported separately for cold and warm connections. Each is measured for Brindle, for pgvector with a post-filter, for pgvector with an iterative scan, and for exact search.
- **Agent behaviour.** Tool calls and searches per query, which tools actually get used, how runs end as one of finished, limit, timeout or error, the invalid-argument rate, and the repeat rate.
- **Agent against fixed.** The same eval set run in `--mode agent`, in `--mode fixed`, and in `--mode fixed --no-relax`, comparing the share of queries that end with at least five results, precision@5, latency, tokens, and dollars per query.

The method is written up in [docs/EVALUATION.md](docs/EVALUATION.md).

## Limitations

These are known limits of the design.

- **One city, one snapshot.** The results do not generalize to other markets, and listing IDs are not stable across Inside Airbnb snapshots.
- **Name scrubbing is best-effort.** Review text has probable personal names replaced with `[name]` before it is embedded. On a held-out sample of real reviews that catches 96.5% of mentions of the host's name, and about one word in five it removes is not a name. It misses names written in lower case, names that are also months or places at the start of a sentence ("June was a great host"), and names in scripts without capital letters. A host's own first name in a listing's title or description (0.6% and 0.9% of all listings, counting individual hosts rather than companies) is embedded as the host wrote it, and a title is shown as written in `scout ask`'s output. `scout ask --redact` leaves listing names, listing ids and the agent's own words out, and the bug-report and PR templates ask for it before any output is posted publicly. The method and the numbers are in [docs/DATA.md](docs/DATA.md) § 4.
- **Reviews are not searchable.** They are stored so that they can be cited, and a capped excerpt feeds the listing's embedding, but the unit of search is the listing. A query about something that only a reviewer mentioned may miss.
- **`OR` is not pushed down.** Brindle pushes equality and ranges that are combined with `AND`. Disjunctions run one retrieval per branch and then merge, up to a cap of 4 branches. Past that cap Scout post-filters instead, and records that it did.
- **Coordinates are approximate.** Inside Airbnb offsets listing locations for privacy, and Scout has no map. "Near the water" only affects ranking: no distance or area filter is applied to it.
- **Nulls exclude.** A listing with no rating does not satisfy `rating >= 4.5`, so filtering on quality quietly drops new listings. The trace says when a filter did this.
- **No availability or pricing intelligence.** Scout cannot answer a question like "is it free in June". Dates are out of scope. Parse is told to report requests like that as unsupported instead of quietly ignoring them.

## Development

Setup, the parallel-worktree workflow, and the daily loop are documented in [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md). The design rationale is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), and the conventions are in [docs/CODING_STANDARDS.md](docs/CODING_STANDARDS.md).

```bash
uv run ruff check . && uv run ruff format --check .
uv run mypy
uv run pytest -m "not integration"    # unit tests, no database needed
uv run pytest                          # everything, needs docker compose up
```

## Attribution and license

The listing and review data comes from [Inside Airbnb](http://insideairbnb.com) and is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Inside Airbnb is a mission-driven project that reports on the effect of short-term rentals on housing, whereas Scout is a guest-side search demo and is not affiliated with it. No Inside Airbnb data is redistributed in this repository. See [docs/DATA.md](docs/DATA.md) for the details.

Scout's own code is [MIT licensed](LICENSE). The data's attribution is in [NOTICE](NOTICE).

Built with AI assistance (Claude Code), as [Brindle](https://github.com/adriendinzey/Brindle) was, whose README calls it "fully vibe-coded".
