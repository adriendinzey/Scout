# Scout — Architecture

## 1. Shape of the system

```
scout ask "<query>"
        │
        ▼
┌───────────────────────────────────────────────────────────────────────┐
│  LangGraph StateGraph (src/scout/graph/)                              │
│                                                                       │
│   --mode agent  (default)                                             │
│     parse ──▶ agent ──▶ answer                                        │
│                ▲  │                                                   │
│                │  ▼                                                   │
│                tools:  search_listings   count_matches   field_stats  │
│                        get_listing       get_reviews                  │
│                                                                       │
│   --mode fixed  (the baseline the agent is measured against)          │
│     parse ──▶ retrieve ──▶ check ──┬──▶ answer                        │
│                  ▲                 │                                  │
│                  └───── relax ─────┘                                  │
└───────────────┬───────────────────────────────────────────────────────┘
                │
     ┌──────────┴──────────┐
     ▼                     ▼
 Anthropic API      PostgreSQL 17
 (parse/agent/       ├── brindle  (filtered vector search)
  answer)            └── vector   (pgvector — evaluation baseline)
```

Four layers, kept separate so each is testable on its own:

| Layer | Package | Depends on |
|---|---|---|
| **Pure logic** | `filters`, `sql`, parsing, the document template, the loop limits, relaxation rules | nothing external — unit-testable with no database and no API |
| **Retrieval** | `scout.retrieval` | PostgreSQL |
| **Tools** | `scout.tools` | retrieval + pure logic; **no LLM** |
| **LLM boundary** | `scout.llm` | the Anthropic API, behind an interface |
| **Graph** | `scout.graph` | all of the above, wired by LangGraph |

**Rule:** new logic goes in the pure layer wherever it can. Filter-to-SQL mapping,
the loop limits, relaxation rules, amenity parsing, and name scrubbing are all
pure functions with no I/O — that is why they can be tested exhaustively and
cheaply.

Parse runs before either mode and is deliberately *not* agentic: it is one
grounded, schema-validated call producing `filters`, `semantic_query`, and
`unsupported_constraints`. Keeping it deterministic is what makes the expensive
schema grounding cacheable, and it means the agent starts from a validated filter
set rather than inventing one.

## 2. The agent loop, and what the code refuses to let it do

In `--mode agent`, a single `agent` node runs a tool-use conversation with Claude:
on each turn the model either calls a tool or says it is done, the node executes
the tool, appends the result, and loops. **The model chooses which tool to call
and with what arguments; the code decides what it is allowed to do.**

The loop is written out explicitly. No `create_react_agent`, no prebuilt agent
helper, anywhere in the codebase — the control flow, the stopping conditions, and
the trace are the part of this project worth showing, and a prebuilt agent hides
exactly those. The same reasoning applies to the graph itself: an explicit
`StateGraph` with named nodes and visible edges, so it can be rendered as a
diagram generated from the compiled graph rather than drawn by hand.

### The tools

Each tool is a plain Python function with a JSON schema, a Pydantic-validated
input model, and its own unit tests. Results are compact JSON, never prose.
Filters are validated against the same model Parse produces, so invalid arguments
come back as a structured error the model can read and correct — and the error is
recorded in the trace, because how often the model gets its own tool arguments
wrong is a number worth publishing.

| Tool | Input | Returns |
|---|---|---|
| `search_listings` | filters, semantic query, limit | ranked listings: id, name, distance, and the filter-relevant fields |
| `count_matches` | filters | one count — how strict a filter set is, *before* spending a search on it |
| `field_stats` | field name, filters | min, max, median, non-null count under those filters |
| `get_listing` | listing id | the stored fields for one listing |
| `get_reviews` | listing id, limit | stored review excerpts, personal names removed |

There is no `relax` tool. Relaxation is what it looks like when the agent calls
`count_matches` or `search_listings` with different filters — which is the point:
the interesting version of relaxation is a reasoned decision ("only 3 listings
match at £150; the median in Hackney is £180") rather than a blind 15% bump.

`field_stats` takes a column name chosen by the model, so it maps that name
through an allowlist of filterable columns to a `psycopg.sql.Identifier`. An
unknown field is a structured error, never interpolated text.

### The limits

Every one of these is enforced in code, has a test proving it fires, and has a
test proving the run still produces an answer when it does:

| Limit | Default | Why |
|---|---|---|
| Tool calls per query | 10 | The loop must terminate on a budget, not on the model's goodwill |
| `search_listings` calls per query | 4 | Searches are the expensive call — embedding plus a ranked scan |
| Guest count | — | A filter set that lowers `min_accommodates` below the parsed value is **rejected** with a structured error. A place that cannot fit the group is useless however well it scores |
| Repeated calls | — | An identical call with identical arguments is not executed twice: the cached result is returned and the repeat is noted in the trace |
| Cost | $0.10/query | Priced from real token counts as the loop runs, not estimated |
| Wall clock | 60 s | |

When the loop stops for any reason other than Claude finishing, the Answer node
**must say what could not be satisfied**. A truncated search that reads like a
complete one is the worst output this system can produce.

Before its final turn the model states, in a sentence or two, what it searched,
what it changed and why, and what it could not satisfy. That text goes into the
trace and into the answer's transparency section.

### Why `--mode fixed` exists

`--mode fixed` is the original hardcoded path: search, and if fewer than
`thin_result_threshold` rows come back, loosen one filter by **rule** — the most
restrictive constraint, measured by how many rows it excludes — and search again,
at most `max_relaxations` times. It shares the retrieval code, the relaxation
vocabulary, the guest-count rule, and the trace shape with agent mode; only the
*decision* differs.

It is not dead code, and it is not a fallback. It is the comparison that makes the
evaluation mean something: does letting the model choose tools actually beat a
hardcoded path, on result rate, precision, latency, and dollars? If it does not,
that is a real finding and the README says so. `--no-relax` narrows it further to
a single search, for the "does the loop help at all" control.

## 3. The LLM boundary

Nodes never import `anthropic` directly. They call a protocol with two
implementations:

- **`AnthropicBackend`** — the real API. Caches the stable prefix (system prompt,
  grounding block, tool definitions) and reports token usage so every call has a
  dollar figure attached.
- **`FakeBackend`** — deterministic canned responses, including scripted tool-use
  turns, so a whole agent loop can be exercised with no network. This is what
  tests and CI use, and it is the default so an unconfigured checkout cannot spend
  money.

The protocol is multi-turn: it takes a message list that may contain `tool_use`
and `tool_result` blocks, returns the assistant turn plus its stop reason, and
reports `Usage` per call. A single-shot "prompt in, JSON out" interface cannot
express a tool loop, and Parse is just the one-turn case of the same call.

Every LLM output is validated with Pydantic **before** it reaches the database or
the answer — a parse into `Filters`, a tool call into that tool's input model. An
invalid parse is retried once with the validation error fed back, then fails
loudly. An invalid tool call is returned to the model as a structured error and
counts against the tool budget.

Model IDs come from settings (`model_parse`, `model_agent`, `model_answer`), never
from a node.

## 4. Retrieval

### Why the filters go *into* the index

The whole point. Given `WHERE price < 200 AND accommodates >= 2 ORDER BY embedding
<=> $1 LIMIT 10`, there are three ways to run it:

1. **Post-filter** — vector search first, filter the results. Cheap, but if only
   2% of listings match the predicate, the top-100 nearest may contain almost no
   matches. Recall collapses.
2. **Pre-filter** — filter first, then scan the matches exactly. Correct, but
   throws away the index.
3. **Pushdown** — evaluate the predicate *during* graph traversal, so the search
   budget is spent on nodes that can actually be returned. This is Brindle.

Scout measures all three, plus exact search as ground truth. If pushdown does not
win on real queries, the report says so.

### The constraints Brindle imposes

Verified against Brindle at the pinned commit. These are not guesses — they shape
the schema.

| Constraint | Consequence for Scout |
|---|---|
| Filterable columns must be `bool`, `int2`, `int4`, `int8`, `float4`, `float8` | Neighbourhood, room type, and property type are **integer foreign keys**, not text. Timestamps are refused |
| Filter columns must be **key columns after the vector**, never `INCLUDE` | `EXPLAIN` must show `Index Cond`, not `Filter`. An integration test asserts this |
| Only `=`, `<`, `<=`, `>`, `>=`, `BETWEEN` joined by `AND` are pushed down | `OR` and `NOT` are not. Disjunctions fan out into one query per branch and merge (§5) |
| PostgreSQL allows ≤ 32 key columns per index | The vector plus every filter column must fit in 32. The amenity boolean budget is what is left over |
| A ranked scan returns at most `brindle.ef_search` rows | `SET brindle.ef_search` ≥ the candidate pool. Config rejects a pool larger than `ef_search` at startup rather than letting `LIMIT` silently under-return |
| A NULL vector is skipped by ranked scans | Every indexed listing must have an embedding. The index build asserts this |
| Each connection decodes its own copy of the index | **~1.9 KB/node at 384 dims** (measured: 887 B/node at 128 dims, of which 512 B is the vector). London ≈ 172 MB **per backend**. Pool size is a memory multiplier — default 4 |
| A new connection pays a one-time decode cost | Use a long-lived pool. Report **cold and warm latency separately**, never just warm |
| Storage is a whole-index blob; every write rewrites it | Load all rows, *then* `CREATE INDEX`. Never insert row-by-row into an indexed table |
| Build is single-threaded | Index builds take minutes. Record the time in the eval report |

### Disjunctions

Brindle does not push down `OR`, so `filters.neighbourhoods = ["Hackney", "Islington"]`
becomes two retrievals merged by distance and deduplicated by listing id. Fan-out
is capped (default 4). Past the cap, Scout falls back to a post-filter and
**records in the attempt that it did**, because that weakens recall and a silent
fallback would corrupt the evaluation.

## 5. Schema

`listings` holds one row per searchable unit. Its filterable columns are typed for
Brindle; its text columns are for display and for building `doc_text`.

Nullability is load-bearing: **a NULL satisfies no comparison**, so `rating >= 4.5`
silently excludes every listing with no rating. Parse and Check both have to know
this, and the Answer node says so when a quality filter was applied.

Full column list: `migrations/0001_initial.sql`, which is the authority on the
column types, on which columns are nullable and why, and on how much of the
32-key-column index budget is left for amenity booleans. `0002` amends it with
what the snapshot turned out to contain: `price_usd` became `price_gbp`, because
London's prices are quoted in pounds, and `instant_bookable` became nullable,
because the scrape no longer publishes it.

`0003` spends 13 of the 15 amenity slots on `has_*` booleans, and records the
reasoning: the criterion is selectivity against demand, because a predicate
applied after the ranked scan keeps roughly its prevalence share of the
candidate pool. Wifi is in 97% of listings, so checking it afterwards is nearly
free; pets allowed is in 13%, so it turns 100 candidates into about 13 rows.
Which amenity each column filters is not inferred from its name: `amenities`
gains an `indexed_column`, filled from the group table in
`src/scout/data/amenities.py`, so the 141 spellings that mean one of the 13
amenities all resolve to the right column and `is_indexed` is generated from it
rather than maintained beside it. A second flag, `is_canonical`, marks one
spelling per column: the filter layer wants every spelling mapped, while the
parse vocabulary wants one name per amenity, or the cached prompt prefix would
offer the model "Free driveway parking on premises - 20 spaces". The booleans are derived data — every load
recomputes them from the amenity array in the same transaction, and
`scout data amenities --backfill` recomputes them on demand.

## 6. What gets embedded

One document per listing: name, description, neighbourhood name, room and property
type, the amenity list, and a capped amount of recent review text (~150 words).
Host and reviewer names are removed **before** embedding, not just before display.

The exact embedded string is stored in `doc_text` so embeddings can be regenerated
and debugged. The template is **one tested function**, `build_doc_text` in
`scout/data/document.py`. If the document shape drifts between what was indexed
and what a query builds, retrieval quality decays in a way that is very hard to
spot.

### The shape, and why in this order

```
<name>
<property type> (<room type>) in <neighbourhood>.
<description>
Amenities: <distinctive amenities, most asked-for first>.
Guest reviews:
<newest review, names scrubbed>
<next review>
```

`all-MiniLM-L6-v2` reads **256 word pieces**, two of them its own `[CLS]` and
`[SEP]`, and silently drops everything after that. The order is therefore a
ranking of what tells one listing from another. The name and the kind of place
come first because they are short and always present. The host's description
follows, since it is the richest text and Airbnb caps it at about 100 words. The
amenities come next, then what guests said. Reviews go last on purpose. They are
the longest section and the most repetitive one, so when the budget runs short
they are what gives way.

Plain lines with two short headings, rather than prose or labelled fields. The
headings cost 5 word pieces and keep the stored text readable for
`scout data show-doc`. Labels on every field would spend pieces on words that
appear identically in all 92,633 documents.

- **Amenities are filtered and sorted.** The 32 amenities present in more than
  30% of the snapshot's listings are left out: smoke alarms, hangers, cooking
  basics, and wifi at 93%. They describe nearly every listing and would spend
  the space a distinctive amenity ("Lake access", "Private hot tub") needs. They
  stay in `listings.amenities`, and the ones guests filter on are filters. Their
  variant spellings go with them, so "Fast wifi – 300 Mbps" and "55 inch HDTV
  with Netflix" are left out too, because they say what "Wifi" and "TV" say. Five
  amenities above the line are kept because they describe the kind of stay a
  query asks about: a dedicated workspace, self check-in, a bathtub, a
  dishwasher, and long-term stays. What remains is deduplicated and placed in
  a fixed order, whole amenities only and never part of one, up to 60 estimated
  word pieces. That ceiling binds for 29% of listings, so the order
  decides what survives. Alphabetical would let the first letter decide, and a
  "Private hot tub" would lose to anything starting with A. Amenities guests ask
  for by name therefore come first: any spelling an amenity group claims, from
  a hot tub to free street parking. The rest follow, shortest first, because a
  long entry is usually a host's own description or a detailed variant of
  something shorter. Ties are broken alphabetically, case-insensitively and
  then exactly, so the order is total. Amenities are separated by semicolons,
  because some carry commas of their own ("Exercise equipment: free weights,
  yoga mat").
- **Reviews are newest first.** Ties on date are broken on the text, so the
  order never depends on the order the rows arrived in. Markup (`<br/>`) and
  entities are removed, names are scrubbed (`docs/DATA.md` section 4), and the
  excerpt stops at 150 words or at the document budget, whichever comes first.
  The review that crosses the limit is cut at a word boundary, and older ones are
  dropped rather than squeezed in after it. Chinese and Japanese, written without
  spaces, are cut by character instead, or a long review would count as one
  "word" too big to keep and take every review after it out with it.
- **Deterministic.** The same rows give the same string, byte for byte. Nothing
  reads the clock, the settings, or the database.

### The budget, and how often the model still truncates

The template has to stay pure, and the tokenizer lives behind the optional
`embed` extra that CI does not install. So the budget is kept in **estimated**
word pieces. `estimate_word_pieces` follows the tokenizer's first pass:
punctuation and CJK characters count one each, digits split every few
characters, and Hangul syllables count 2.5 each because the uncased tokenizer
decomposes them. Latin words are costed by length from a table fitted to the
snapshot's own text. The table was then set a little above the mean, because
the words a listing document is full of ("dishwasher", "lockbox") and the
French, German and Spanish reviews split further than everyday English does.
Each section takes what it needs from one budget of **230 estimated pieces**, in
order, which leaves 24 of the model's 254 as margin for the estimate running
low.

Measured with the model's own tokenizer over every document in the 2026-06-19
London snapshot (92,633 documents):

| | Word pieces, with `[CLS]`/`[SEP]` |
|---|---|
| Median | 212 |
| 90th percentile | 230 |
| 99th percentile | 268 |
| Longest | 372 |
| **Over the model's 256** | **1,966 documents (2.1%)** |

In 1,965 of the 1,966, the cut lands inside the review excerpt, and in the
other it lands in the amenity line. The model drops a median of 6 trailing
review words (at most 46). No name, type line or description is ever cut. For
the other 98%, `doc_text` is exactly the text the model reads. A budget of 240
was tried while the template was being tuned: it roughly doubled the overrun, to
4.4%, to gain about 9 pieces per document. That is not worth giving up a
`doc_text` that matches what was embedded.

How the shape was chosen matters as much as the numbers. A first version
budgeted 190 *whitespace words* and ran 41% of documents past the limit, worst
case 1,030 pieces, a Korean review. Word counts are not word pieces.

### When documents are written

`scout data load` rebuilds every document as its last step, inside the load's
transaction, so a database never holds documents describing a previous snapshot.
`scout data docs` does the same for a database that is already loaded. Only a
document whose text changed is written, and **writing one clears that listing's
embedding**. An embedding of text that no longer exists is worse than none,
because nothing downstream can tell it is stale, while a NULL is exactly what the
embed step looks for. This is also how a reload with new reviews re-embeds the
listings whose excerpt moved: the listing row is unchanged, but its document is
not. A second run writes nothing.

### Embedding

`scout data embed` encodes `doc_text` as stored, with no further truncation,
into a 384-dimensional `all-MiniLM-L6-v2` vector on CPU. It needs the optional
`embed` extra, because the extra pulls in torch. `sentence_transformers` is
imported inside one function in `scout/data/embed.py` and nowhere else, so the
CLI, the unit tests and CI all run without it. A unit test checks this in a
fresh interpreter.

- **The work left is the data.** The step encodes every listing whose
  `embedding IS NULL`, in primary-key order and in batches of
  `SCOUT_EMBEDDING_BATCH_SIZE` (default 64). Each batch commits on its own. An
  interrupt loses at most the batch in flight, and a re-run carries on from the
  NULLs. No bookkeeping table exists, so none can disagree with the data.
- **A vector is checked before it is stored.** Every vector must have exactly
  `SCOUT_EMBEDDING_DIMS` finite components and a norm within 1e-3 of 1.0, and
  the encoder must return one vector per document. If any vector fails, nothing
  from its batch is written. The library's `normalize_embeddings=True` does the
  normalizing, and the check is there because dropping that flag would fail
  silently. Cosine ranking (`<=>`) over vectors that are not unit length returns
  the wrong neighbours without an error.
- **A vector is only stored beside the text it came from.** Each batch is
  claimed with `SELECT … FOR UPDATE SKIP LOCKED`, encoded, staged with `COPY`,
  and written with one `UPDATE`, all in one transaction. The document therefore
  cannot change between being read and its vector being stored, and a second,
  overlapping run never encodes the same rows. The step never waits on a row lock,
  so it can never be half of a deadlock with a load. A row that a running load holds is
  skipped, reported as missing, and embedded by the next run. A batch that was
  interrupted before its commit is encoded again on resume; nothing from it was
  stored.
- **Every listing gets a vector, or the command fails.** A ranked scan skips a
  NULL embedding without an error, so a listing with no vector is silently
  missing from every search. The command exits non-zero unless every listing
  has a vector. A listing with no document is reported separately, since
  `scout data docs` fixes it.

The defaults were measured on 8 CPU cores over 2,048 London documents:
48 documents/s at batch 32, 56 at 64, 55 at 128 and 53 at 256. Throughput stops
improving after 64, and 64 rows is about a second of work lost to an interrupt.

## 7. State, the trace, and cost

Every run gets a `run_id` and a series of step records — one per node and one per
tool call:

| Field | Notes |
|---|---|
| `run_id`, `step_index` | |
| `kind` | `node` or `tool_call` |
| `name` | `parse`, `search_listings`, … |
| `input_summary`, `output_summary` | truncated; review text scrubbed **before** it is written, not before it is displayed |
| `latency_ms` | |
| `input_tokens`, `output_tokens` | from the API response usage, never estimated |
| `cost_usd` | token counts × the price table |
| `error` | structured, when a step fails |

Runs and steps are stored in Postgres (`runs`, `run_steps`) and written as one
JSONL file per run under a gitignored directory, so a trace survives a database
that was torn down and rebuilt.

That record is a first-class output, not debug logging. `scout ask` prints the
human trace and the run's total cost; `--trace` adds the step table; `scout trace
<run_id>` replays a stored run; `scout runs --last 20` lists recent ones. The
evaluation reads the same records to report tool calls per query, searches per
query, how runs ended, invalid-argument rate, repeat rate, and dollars per query.

Prices live in a table that can be overridden by a file (`SCOUT_PRICE_TABLE`),
because published prices change and a stale number in a report is worse than no
number. A model with no known rate raises rather than costing zero.

If `LANGSMITH_API_KEY` is set, traces are also sent to LangSmith. It is strictly
optional: everything above works without it, no test depends on it, and it is the
one path that sends query and listing text off the machine — so it stays off
unless the key is present deliberately.
