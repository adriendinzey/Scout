# Changelog

Notable changes to Scout. Format loosely follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- **A run ends in a written answer.** One more node, the same in both modes, ranks what was
  found and asks the model for up to three recommendations. With each reason the model
  returns words copied from the listing's reviews or stored facts. Code finds them in the
  document they were said to come from, prints that document's own words under the reason,
  and drops a reason with nothing real behind it. Whether they support the reason is left
  to the reader. Each listing's price and its amenities are written by code. The last
  20 of a query's 60 seconds are kept for it (`SCOUT_ANSWER_TIMEOUT_S`), and when the model
  gives nothing usable, code writes the answer without reasons and says that the reviews were
  not weighed. `--json` has
  it under `answer`, and `--redact` leaves out the reasons and the guests' words.
  The first ten whole runs on the real model showed what to fix: the common amenities each
  listing lists are now among the facts sent, a reason that turns one guest into two is
  dropped, and a reply cut short is used as far as it got.
- **The answer says what matters without being asked.** A listing that breaks one of the
  request's filters comes after those that break none, under a heading that names what it gives
  up: "If you could go £12 over your £90 a night:". So does a room when the guest named no kind of
  place and a whole one breaks none. At most three sentences come first, each only when it could
  change what is booked: how the budget was read, a price in another currency included, that
  nothing is sure to meet the whole request, that a place that does may not have been seen, that
  the search was cut short, and what could not be checked. A place rated under 3.5 by three guests
  or more, or more than a quarter over the budget a night, is not offered while there is another. `--json` has
  `answer.recommendations[].trade` and `parse.unsupported_constraints[].kind`, and `--redact`
  keeps both. Tried on three requests with the real model.
- `scripts/answer_check.py` and `scripts/whole_runs.py`, which try the answer's prompt and
  whole runs on the real model within a set budget, and call nothing without `--send`.
- The eval set: 75 queries in `eval/queries/queries.toml`, each with the filters it
  should parse to, the asks that must be reported as unsupported, and a reference
  phrase to rank by. Claude drafted them, and no person has reviewed the whole set
  yet. `scout eval check` compares the set with the loaded database and fails on a
  name it does not hold.
- `scout eval label`, which shows the nearest listings that match a query's expected
  filters, found by exact search, and records whether each is a good answer. The
  judge sees neither rank nor distance. Every answer is saved as it is given, "not
  relevant" is recorded as well as "relevant", and a label file is refused once the
  query's wording or the snapshot has changed.
- Every relevance label says whether a person or Claude made it. One that does not say is
  refused, and `scout eval check` prints who judged each query. I judged 10 of the 75
  queries and Claude 61, and the other four match nothing. `docs/EVALUATION.md` § 2 says how
  far Claude's labels can be trusted.
- `Retriever.search_exact`: the true nearest listings for a filter set, by reading
  every row. It raises rather than answer from an index, and is the reference recall
  will be measured against.
- `scout eval retrieval`, which compares Brindle with pgvector filtering afterwards,
  pgvector's iterative scan and an exact scan, on the eval set's own filters and phrases:
  how many of the true ten nearest each finds, how many of its first five were judged good
  answers, and how long it takes, cold and warm. Differences come with an interval, and a
  method is called better only when that leaves out zero. An index is credited only with
  searches it served. It also measures what ordinary indexes on the filter columns do, in a
  transaction it rolls back. It calls no model, and stops when other work is running. It
  measures Brindle 0.0.1 with pgvector 0.8.0, and 0.5.0 with 1.0.0, by the same rules. What else
  differs between the two runs is in `docs/EVALUATION.md` § 3. `docs/RETRIEVAL_RESULTS.md`
  has both. **On the newer pair, pgvector's iterative scan wins:** what they find is too close to call,
  and Brindle is slower. On the older one it was a trade-off.
  `docs/EVALUATION.md` § 3 lists each choice that could tilt the result, and which way.
- Project skeleton: `uv` project targeting Python 3.12, ruff, mypy (strict on
  `src/`), and pytest with unit/integration separation.
- Docker Compose PostgreSQL 17 image carrying **Brindle** and **pgvector**, both
  pinned, in one database, so retrieval baselines compare identical rows. The container records its Brindle commit at
  `/etc/brindle-commit.txt`.
- GitHub Actions CI: lint + types, unit tests, and an integration job that builds
  the database image and runs the database-backed tests.
- Typed settings object covering the LLM backend, database, embeddings,
  retrieval, and the agent loop. Defaults to the **fake** LLM backend so an
  unconfigured checkout cannot spend money.
- Cost accounting with published per-model rates, prompt-cache and Batch-API
  discounts, so every run can report dollars alongside tokens.
- `scout doctor`, which verifies the database and both extensions.
- `scout data migrate`, which applies the numbered SQL migrations in
  `migrations/` and records them in `schema_migrations`. Running it again is
  a no-op; a migration edited after it was applied, or recorded with no file
  left in the repository, is an error rather than a silent divergence.
- The schema Scout searches: `listings`, `reviews`, and the neighbourhood,
  room-type, property-type and amenity lookup tables. Filterable columns are
  typed for Brindle pushdown, personal fields are absent by construction
  rather than nulled, and the index key budget leaves room for 15 amenity
  booleans alongside the vector and the 16 other filters.
- Integration tests asserting the project's premise: a predicate is pushed into
  the Brindle index as an `Index Cond` rather than applied as a post-scan
  `Filter`, across every supported predicate shape; returned rows satisfy the
  predicate; a ranked scan is bounded by `ef_search`; and NULL attributes satisfy
  no comparison.
- Parallel-development tooling: `scripts/worktree.sh` gives each task its own
  worktree, virtualenv, and Postgres container on a free port;
  `scripts/db.sh` wraps Compose with the sandbox's settings.
- The filter vocabulary and the mapping from it to SQL: a validated `Filters`
  model where `None` means unconstrained, and a builder that composes one
  parameterized filtered-vector query per disjunction branch. Fan-out is capped;
  past the cap, and for an amenity with no indexed column, the plan applies the
  condition after the scan and **records that it did**, because that weakens
  recall and a silent fallback would corrupt the evaluation. Filters that
  exclude NULLs are reported back, since a comparison against NULL is never
  true and the answer has to say so.
- The LLM boundary every node uses to reach Claude: one multi-turn call shape that
  carries `tool_use` and `tool_result` blocks and reports its stop reason, so the
  agent loop and the single-turn Parse call are the same call rather than two
  interfaces. Behind it sit the real Anthropic client — which marks the stable
  prefix cacheable, tool definitions and grounding block together, while the
  query stays outside it — and a deterministic fake that scripts a whole
  tool-use conversation with no network. The fake is the default, so an
  unconfigured checkout still cannot spend money, and no test reaches the
  network: the unit suite has its sockets taken away rather than being trusted
  not to use them. Structured output is requested as a JSON schema; prose is
  never parsed. **No failure is reported as an empty result** — an API error, a
  refusal, a body truncated at `max_tokens`, and output that does not match the
  schema each raise their own error, and the ones that follow a billed call
  carry their token counts, so a run's cost is not understated by exactly the
  calls that went wrong. Token and dollar totals accumulate per run, broken down
  by node and by model.
- `scout data load`, which streams the two Inside Airbnb CSVs into PostgreSQL.
  Host and reviewer identity is dropped while parsing, by typed rows that have
  no field to put it in, so nothing downstream has to remember to remove it.
  Reviews are capped at the most recent few per listing, chosen with a window
  function over the staged rows rather than tracked per listing in memory: peak
  memory over the 2.2 million row review file is under 60 MB. A reload replaces
  rather than duplicates and keeps the generated listing ids stable, because
  reviews and later relevance labels reference them, and it drops `doc_text`
  and the embedding of any listing whose document inputs changed rather than
  leaving an embedding of text that no longer exists. A row that cannot be
  stored — a missing `minimum_nights`, a value no column can hold — is counted
  and reported by column rather than taking the load down with it, and a file
  that yields no usable listing at all is an error rather than an empty
  database. The snapshot's release date is required and recorded beside the
  data, since listing ids are not stable between releases.
- Amenity grouping and the **13 indexed amenity booleans**, in migration
  `0003`. One London snapshot writes 8,735 distinct amenity spellings for a few
  hundred actual amenities, so each group matches whole strings rather than
  substrings: "Dryer", "Free dryer – In unit" and "Paid dryer" are one
  appliance, while "Hair dryer" — in 68% of listings — is not, and "Garden
  view" is not outdoor space. Free never merges with paid. Which amenities earn
  a column was chosen from real frequency counts on selectivity against demand,
  not popularity: a predicate applied after the ranked scan keeps roughly its
  prevalence share of the candidate pool, so wifi (97.1% of listings) stays an
  array post-filter while pets allowed (13.3%) gets a column. 13 of the 15
  available slots are spent, for 30 of PostgreSQL's 32 index key columns.
  `scout data amenities` ranks every group against the loaded data — including
  the eight that were considered and rejected, and the most common spellings no
  group claims — and `--backfill` derives the booleans; every load now derives
  them too, in the same transaction as the amenity arrays they come from. Only
  rows whose flags actually move are written, so a second backfill writes
  nothing, and the rows are streamed rather than buffered (43 MB of Python
  objects for 92,633 listings instead of ~320 MB). A schema that has no amenity
  columns is an error even when there are no rows to derive, rather than a clean
  report on a database that cannot hold the answer.
  `amenities.indexed_column` names the column that filters each spelling and
  `is_canonical` marks the one spelling per column that the parse vocabulary
  offers a model — the filter layer wants all 141 spellings mapped, a prompt
  wants 13 names — while `is_indexed` is generated from `indexed_column` so the
  two cannot disagree; the migration
  refuses to run on a database where the old hand-set flag was in use, because
  it records *that* an amenity was indexed and never which column filtered it.
- Two schema corrections the London file forced, in migration `0002`:
  `price_usd` became `price_gbp`, because prices are quoted in pounds despite
  the dollar sign the source prints, and `instant_bookable` became nullable,
  because the scrape has stopped publishing it and NULL is what "the snapshot
  does not say" means. Storing `false` would have invented an answer for
  every one of the 92,638 listing rows the file ships.
- The Parse node, which makes one schema-constrained call to turn a request into
  a validated `Filters`, a semantic query, and the list of things the user asked
  for that no filter can express. The model works in names, never lookup ids:
  the response schema enumerates the neighbourhoods, room types, property types
  and indexed amenities the database actually holds, read once per process from
  the lookup tables, and a name outside that vocabulary is kept out of the
  filters and reported rather than passed to SQL. An invalid answer is retried
  once with the problem fed back and then raises. It never falls back to empty
  filters, which would search the whole corpus and present the result as an
  answer. Parse emits no area filter, because coordinates recalled for a
  landmark would be a guess. The system prompt and the response schema are
  byte-stable across queries, so the prefix can be cached once the model's
  minimum is met (see Changed).
- Documentation: architecture, data licensing and privacy rules, development
  setup, evaluation method, coding standards, and roadmap.
- A privacy audit for the two hard constraints that fail silently — no personal
  data stored, no Inside Airbnb data in the repo. A stray `host_name` column
  returns perfectly correct rows and a committed CSV passes every other test, so
  the audit runs in the **unit** suite, on every pull request, rather than only
  where Postgres is available: no migration and no string literal under `src/`
  names a dropped personal column, no `reviewer_*` column exists at all, the
  dropped-fields table in `docs/DATA.md` and the list the code enforces are
  asserted to name the same columns, the data and trace directories are ignored
  by git with nothing tracked under them, and no tracked file is corpus-shaped.
  Each scan is pointed at a planted violation and asserted to fire, because a
  scanner that cannot fail reads like coverage. The schema check that already
  existed had kept its own copy of the dropped-fields list, which had drifted
  narrower than the rule by two columns a later snapshot added; it now imports
  the one list. `docs/DATA.md` § 6 previously claimed tests for the name
  scrubber and the run store, neither of which is built; it now separates what
  is enforced at this commit from what is not, and the audit fails the moment
  the scrubber lands so the two are updated together.
- The **listing document template** and the **name scrubber**, in
  `scout/data/document.py`. `build_doc_text` turns a listing and its newest
  reviews into the exact text that gets embedded, stored in `doc_text`: name,
  kind of place and neighbourhood, description, the amenities that are not in
  more than 30% of listings, then scrubbed review excerpts, newest first. The
  order is a ranking, because `all-MiniLM-L6-v2` silently drops everything past
  256 word pieces. Each section draws on one budget of estimated word pieces, so
  a long description shortens the review excerpt rather than pushing it out of
  the model's view. Measured with the model's tokenizer over all 92,633 London
  documents, 98% fit whole, and in the other 2% the model drops a median of 6
  trailing review words and nothing else. `scrub_personal_names` replaces
  probable names in review text with `[name]` before embedding. It removes 96.5%
  of mentions of the host's name on a held-out sample of real reviews, at about
  80% precision, and its misses are documented in `docs/DATA.md` § 4. Every
  `scout data load` rebuilds the documents inside the load's transaction and clears the
  embedding of any listing whose document changed, which also covers a reload
  with new reviews. `scout data docs` does the same for an already-loaded
  database, and `scout data show-doc <id>` prints one document and says whether
  the stored copy is current.
- `scout data embed`, which encodes each listing's `doc_text` into a normalized
  384-dimensional `all-MiniLM-L6-v2` vector on CPU. It resumes from the data:
  the listings whose embedding is NULL are the work left, each batch commits on
  its own, and an interrupt loses at most one batch. Every vector is checked
  before it is stored, for its dimension, for finite values and for a norm
  within 1e-3 of 1.0, since cosine ranking over vectors that are not unit
  length returns the wrong neighbours without an error. A bad vector fails its
  whole batch, and the error names the listing. Each batch is claimed with
  `FOR UPDATE SKIP LOCKED`, so a document cannot change while its vector is
  being computed, two overlapping runs never encode the same listing, and the
  step never waits on a row lock that a load holds. The command exits non-zero
  unless every listing ends with a vector, because a NULL embedding is silently
  missing from every ranked scan. The model is loaded only when there is work
  to do, and `sentence_transformers` is imported in one function, so the CLI and
  CI never pull in torch. The default batch size of 64 is based on a
  measurement: throughput stops improving after 64. On the London snapshot,
  after an interrupt and a resume, all 92,633 listings are embedded (88,281 of
  them in the resumed run's 28m45s, at 51.2 listings/s on 8 CPU cores).
- `scout data index`, which builds Brindle's index and the
  pgvector HNSW baseline it is measured against. The Brindle index has 30 key
  columns: the embedding, every filter column and the 13 amenity booleans, all
  as key columns so a `WHERE` is pushed into the index. The baseline indexes
  `(embedding::real[])::vector(384)`, so both indexes are built from identical
  vectors with nothing to keep in step. Both use `m = 16, ef_construction = 64`,
  both builds are single-threaded, and both are queried at one `ef_search`. The
  build refuses, before anything is built, a NULL embedding, a vector of the
  wrong width or with a NaN, infinite or zero-length value, amenity columns that
  disagree with the code, and more than 32 key columns (it shows the
  arithmetic). Replacements are built beside the old pair, which readers keep
  using, and the two are swapped in together under a bounded lock, each with its
  record in the new `index_builds` table (`migrations/0004`). The command then
  explains a filtered query on the real table and exits non-zero unless the
  Brindle scan node carries the filter as `Index Cond`.
- `SCOUT_EF_SEARCH` is capped at 1000, the most `hnsw.ef_search` accepts, since
  the pgvector baseline is queried at the same value as Brindle.
- The search path both modes run on. A search
  embeds the semantic query with the corpus's encoder and checks the vector the
  way every stored one was checked, runs one statement per disjunction branch
  in sequence on one pooled connection, merges by distance with ties broken on
  listing id, and returns candidates with lookups resolved to names, plus an
  attempt record: the filters, every branch's real row count and latency, the
  columns filtered after the scan, and the columns whose NULLs were excluded.
  `brindle.ef_search` is set inside each search's own transaction, so it can
  neither leak to the next user of a pooled connection nor be capped by a lower
  value one left behind. The pool opens with one connection and grows only under real
  concurrency. A database error raises with the
  attempt's context and discards any branch that had already succeeded; it is
  never an empty result. No single statement may run longer than the query's
  whole wall-clock budget, a backstop against a hung branch. A search refuses a
  table without the Brindle index, and checks again at the start of every attempt, under a lock taken first, so
  a reload that drops the index under a running process cannot slip between
  the check and the search. Custom plans are forced for the attempt, so the
  plan that is read is the plan that runs however often a query shape
  repeats. float4 values come back as they were written (4.7, not 4.69999981).
- `scout ask`, over an explicit LangGraph `StateGraph` with no prebuilt agent
  helper, which a unit test enforces. It first parsed a request and searched once;
  the two modes described below replaced that.
  The backend, vocabulary, search path and settings reach the nodes as the
  run's context rather than as state, and each run is priced into its own usage
  accumulator. The trace says what Parse understood, what it could not
  express, each search's branches, rows and latency, and every way a result is
  weaker than it looks: a condition checked after the scan, a capped fan-out,
  listings excluded for a missing value, and a full candidate pool. The model
  and pool load time is reported apart from the run's own time. `--json` prints
  a stable shape versioned by `schema_version` and documented in
  `docs/ARCHITECTURE.md` § 7, with a test that fails if the documented example
  and the output disagree on a key. Lookups appear as names, and coordinates
  are left out. The command exits 0 when a run completes, including an empty
  one. It exits 1 when the run cannot complete, with the reason and anything
  already spent at the API on stderr and nothing on stdout. It exits 2 for a
  blank query, or for a flag whose milestone has not landed. A run that
  could not finish is refused before anything loads or is billed: the default
  fake backend, a missing API key, or a parse model with no published rate.

- `scout ask --redact`, for output pasted into a public issue or PR: listing
  names, listing ids and coordinates left out of the trace and the JSON, which
  is built from an allowlist that fails closed. A failure names only the step
  and the error's type, unexpected errors included, from reading the settings to
  printing the output, and it still says what a paid run cost. Log output at
  every level and warnings are withheld while it runs, and a background thread's
  or an ignored exception's traceback prints only its type. Why it exists is
  under Fixed; what it covers is in `docs/DATA.md` § 4.

- An end-to-end integration test of the whole graph: a scripted fake Parse
  answer into a real filtered search on a Brindle index, over a synthetic
  3,000-listing fixture in a schema the test owns and drops. The services are
  built by `open_services`, as `scout ask` builds them, with only the model and
  the encoder stood in for. It asserts that every returned listing satisfies
  every filter, checked by a query of the test's own, at its true distance to
  the semantic query Parse wrote; that a disjunction runs a branch per value and
  merges them without losing or repeating a listing; that a query nothing
  matches completes with no candidates, no exception and no warning logged; that
  a real run's `--json` has the documented keys, is JSON-native, and under
  `--redact` loses only the listing names, ids and search text; and that no
  connection is opened through Python's socket module, where the Anthropic
  SDK's HTTP client or a model download would open one. The database is reached
  through libpq, below that module.

- The five tools the agent loop will offer the model, in `scout.tools`:
  `search_listings`, `count_matches`, `field_stats`, `get_listing` and
  `get_reviews`, behind one registry that both modes will call. Each takes a
  Pydantic input model, and its JSON schema is generated from that model, with
  each filter's bounds from `Filters` and each name field enumerated from the
  vocabulary Parse grounds in. Tests drive the validator with what the schema
  declares: its example, every bound and one step past it, every listed name.
  Arguments are flat, the shape Parse returns, and name lookups rather than
  ids; Parse's response model and the tools now share that shape
  (`NamedFilters`) and its resolution, so Parse's schema is byte-for-byte
  unchanged. A mistake the model can correct comes back as a structured
  refusal, kept small, from a closed set of codes (`invalid_argument`, `unknown_name`,
  `unknown_field`, `guest_floor`, `not_found`, `unknown_tool`) naming the
  arguments at fault; a database failure raises `RetrievalError` and is never
  an empty result. The guest-count floor is enforced in the tools, so both
  modes meet it. `count_matches` uses the search's own predicate and leaves out
  listings without an embedding, and a test checks it against the search's own
  statements run with no limit. A short search says why it is not a count. Review
  text reaches the model through the same scrubbing function as the embedding,
  and `get_listing` shows no description. Every read a tool makes beside a
  search is read-only and bounded by the query's statement timeout.

- **Parse regression tests on recorded answers.** Twenty-one queries, each with an
  expectation written before it was first answered, replayed through the real Parse
  node on every push with no key, network or cost. A recording keeps the request
  it answered, taken from the one function that assembles the call, and the
  replay refuses any other, so an edit to the prompt, schema, effort, budget or
  model fails with a diff until the answers are recorded again.
  `scripts/record_parse_fixtures.py` records them: an operator action that calls
  the paid API, starts with a canary and a cache check, refuses any backend or
  model but the real default, keeps what it paid for when it stops early, and
  replaces the recordings as one directory. Five runs have been made, for
  $0.0023, $0.0027, $0.0045, $0.0048 and $0.0048. Every filter is right on all 21
  answers, and 19 met their whole expectation, counting all 8 queries the prompt was
  not adjusted for. The other two are listed as known misses, with exactly what is
  wrong, and run as strict expected failures. Answers took 202 to 714 output tokens, thinking included, against the
  4,608 allowed.

- **The agent loop, and the limits it runs inside.** A tool-use conversation in
  which the model picks the next tool and pure functions decide what it may do:
  10 tool calls, counted one by one however many a turn asks for; 4 searches; a
  cost ceiling and a 60-second clock that both include Parse; and no identical
  call run twice, in whatever order its arguments were written. The time that is
  left is also set as the limit on each model call and each database statement,
  since a check between steps cannot interrupt one. That is not a hard stop:
  `docs/ARCHITECTURE.md` § 2 lists what can outlast it. However a run ends it hands on every
  listing its searches found, the reason it stopped, the agent's closing words
  if it gave any, and which of the request's filters those listings may not
  meet. A failing API or database raises instead, unless it timed out with the
  query's time about used up. Tool calls are recorded in one
  shape for both search modes: validated arguments, results as numbers, and the
  kind of any mistake, never its text. It is tested with a scripted model, and
  has run twice on the real one. Its closing summary was partly wrong the first time
  (`docs/FIRST_RUNS.md`).
- The hardcoded baseline the agent will be measured against. It searches, and while a search returns fewer than
  `SCOUT_THIN_RESULT_THRESHOLD` listings it counts what each permitted
  relaxation would match, applies the one that opens up the most, and searches
  again, at most `SCOUT_MAX_RELAXATIONS` times. The relaxations are a closed set
  covering every filter except the group size, which no rule can name, and a
  radius, which no tool takes. Giving up the area, the kind of place or the
  length of stay is a last resort. The same constraint is never loosened twice
  running, and each reason is generated by comparing the two filter sets
  searched. Every search and count goes through the agent's own tools, on the
  agent's clock, and is recorded the same way. However a run ends it hands on
  every listing found, why it stopped, and which of the request's filters those
  listings may not meet.

- **Both search modes behind `scout ask`.** The agent is the default. `--mode`, or
  `SCOUT_MODE`, chooses between it and the hardcoded baseline, and `--no-relax`
  narrows the baseline to a single search. Asked for in agent mode, `--no-relax` is
  refused before anything loads. The graph that parsed a request and searched once
  is gone. The trace now lists every tool call with what it changed from the
  request, what came back and how long it took. It says why the run stopped in plain
  words, which of the request's filters the listings may not meet, what Parse and the
  agent each cost, and when a search returned fewer listings than a count of the same
  filters had found. `--json` gains `mode`, `relaxations`, `explanation` and
  `unmet_filters` under the same `schema_version`, and `--redact` leaves the
  explanation out. A graph that takes more steps than its settings can need is an
  error, not a short result.
- **LangGraph's own uploads to LangSmith are off for every run**, whatever the
  environment says. With `LANGSMITH_TRACING=true` and a key set for some other
  project, it would have sent listing titles, ids, coordinates and the agent's words
  there unscrubbed.
- `scout graph --mermaid`, which prints either mode's diagram from the compiled
  graph. `docs/ARCHITECTURE.md` carries both, and a test fails when they go stale.

- **One order for everything a run found, and the reviews an answer may quote.**
  `rank_candidates` measures every listing against the request itself, whichever
  search found it: its distance to Parse's semantic query, and whether it
  satisfies Parse's own filters. Listings that meet the request come first, then
  the closer ones. Listings within 0.02 of the closest of them count as equally
  close, and a rating weighed by its review count settles those, so one five-star
  review does not beat 4.9 from two hundred. `fetch_evidence` adds up to three of
  each listing's newest reviews, through the scrubber `get_reviews` uses. A failed
  read, or a listing gone since it was found, raises rather than shortening the
  list. No model is involved.

### Changed

- **A search reads every listing that matches, instead of asking Brindle's index.** What it returns is the
  true closest, and a result shorter than was asked for is every listing that matches. On 71 London
  searches this found all of the true ten, where the index with a check of short results found 92.1%, in 38 ms at
  the median and 169 at p95 (`docs/RETRIEVAL_RESULTS.md`).
  - **`SCOUT_SEARCH_METHOD=brindle_index` searches as before.** `SCOUT_EF_SEARCH`, `SCOUT_EXACT_WHEN_SHORT` and
    `SCOUT_DISJUNCTION_FANOUT_CAP` are for that method only. `scout doctor` names the method.
  - **No index has to be built.** `scout data index` is no longer a step of the setup. It is for that setting and for
    `scout eval retrieval`. A database already set up needs nothing, and may keep its indexes or drop them.
  - A database where some listing has no embedding is refused before anything is searched or paid for. The index build
    used to refuse it. Without that, an interrupted `scout data embed` would leave every search saying that no others match.
    With `brindle_index` it is still the build that refuses it. `scout doctor` refuses what a search would.
  - The trace says under each search that every listing was checked, and that these are the closest or that no others match.
  - `--json` is at `schema_version` 3: `attempts[].ef_search` is `null` when Brindle's index was not to be searched.
- **Brindle 0.5.0 and pgvector 1.0.0,** in place of 0.0.1 and 0.8.0. Both moved together, so that
  neither is compared with an old version of the other. No figure measured before this describes
  them.
  - The image installs Brindle's published package, refused unless its checksum is the one in the
    Dockerfile, instead of compiling it. A first build takes about a minute instead of six. **It
    is for x86-64 processors only,** as the package is.
  - **A database loaded before this has to be moved across.** Until then, and on a server that still runs
    an older Brindle than 0.5.0, `scout doctor`, `scout data index` and every command that searches
    refuse and say so. `scripts/upgrade_extensions.sql` does it in one transaction, without
    embedding anything again, and `scripts/db_copy.sh` keeps a checked copy to go back to
    (`docs/DEVELOPMENT.md` § 4).
  - **A search says what answered it.** The new Brindle lets PostgreSQL read every listing where that is
    quicker, or where the index would return too few. The trace and `--json` say whether the index was
    used, going by what PostgreSQL counted while the search ran. An answer is called complete only
    if the whole table was seen to be read. What was not seen is claimed for neither.
  - Nothing is decoded for each connection any more, so a connection holds a few megabytes and its
    first search is hardly slower. The advice to keep the connection pool small is gone, and so are
    `scripts/measure_index.py`, which measured the decoded copy, and the `cold` mark on a search.
    `scout eval retrieval` measures the rest of what the script did.
  - **A filtered search on a used connection takes longer.** On made-up listings, 1.1 to 5 times as long
    as with 0.0.1: more, the fewer listings match. It found as much or more there. On ten London
    searches that few listings match it found less, 71% against 84% (`docs/DEVELOPMENT.md` § 5).
  - A list of areas or kinds past the fan-out cap is tested inside the index, where it used to be
    tested on what the scan returned.
  - Asking for more listings than `ef_search` is answered in full, by reading every one, where it used
    to be refused. `SCOUT_CANDIDATE_POOL` may be larger than `SCOUT_EF_SEARCH`.
  - `--json` is at `schema_version` 2. In `attempts`, `cold`, `requested_branches` and `fanout_capped` are
    gone, each branch has `from_index`, `null` when it is not known, and `index_rows` is `null` when
    the index was seen to answer nothing.
- The README is short, and its details moved into `docs/STATUS.md` (what is built, and
  the test or run behind it), `docs/FIRST_RUNS.md`, `docs/COSTS.md` and
  `docs/GETTING_STARTED.md`.
- "Flat", "apartment" and "house" now mean an entire place, and a room in one means a
  private room. Parse labels the kind of home a request names, and code sets the room
  type where the model left it out. Stating the rule in the prompt alone was tried
  first, and the model kept the word without setting the filter. The prompt's example
  that treated "cottage" as description is gone, because it is a property type.

- **A price given with a length of stay is read as the total for the stay**, and
  divided by its nights, unless the request says it is nightly. "2 nights under
  £200" searches up to £100 a night. The prompt had covered only a stated total.
- Parse's output budget is 4,608 tokens instead of 4,096, because the answer has two
  new fields and the largest one would have left less than 2,000 tokens to think in.
- Eight runtime dependencies updated, `anthropic` to 2.14 among them, which sends
  Parse's name lists in a slightly shorter form.
- `model_answer` defaults to Claude Haiku 5.5 instead of Claude Sonnet 5, so every
  model setting now names the same model. The reason is cost: Sonnet 5 is priced at 20 times as much per token,
  in and out. Whether Haiku answers well enough is for the evaluation to show, and
  `SCOUT_MODEL_ANSWER` still overrides it. A `.env` copied from an older
  `.env.example` still names Sonnet 5 until that line is changed.
- Parse and the agent default to **Claude Haiku 5.5** (`claude-haiku-5-5`)
  instead of Claude Haiku 4.5. It costs a tenth as much ($0.10 and $0.50 per
  million input and output tokens), and a prompt prefix caches from 512 tokens
  rather than 4,096, so Parse's grounding block now caches: 3,790 tokens on
  London, read back by each of four repeat searches. Haiku 5.5 thinks before it answers unless told not to, and its
  thinking is billed as output and drawn from `max_tokens`, so the switch is
  more than a new model ID:
  - A request can carry an effort level, sent as `output_config.effort` beside
    the response format. A request without one sends no field. Both backends
    refuse, before the call, a level for a model not on the boundary's list of
    those that take one, because Haiku 4.5 rejects the field with a 400. A
    test fails until every model in the rate table is on one side of that line
    or the other.
  - Parse asks for `low` effort on every request, and keeps `max_tokens` at
    4,096, now as a budget of its own with the arithmetic beside it: the
    largest answer worth planning for, counted at a pessimistic two characters
    a token, leaves more than 2,000 tokens for thinking. The level is a
    constant, not a setting, because the budget is sized for it and for no
    other, and because one level for every request keeps the cached prefix
    still. A call that still runs out fails loudly, as before.
  - Parse's retry quotes the rejected answer in a new user turn instead of
    replaying it as an assistant turn. A replayed turn would either carry
    thinking blocks, which stay valid only beside the exact turn they came
    with, or drop them and leave the model an answer without its reasoning.
  - `redacted_thinking` blocks, which the API sends when part of the reasoning
    was safety-redacted, are kept and replayed like `thinking` blocks. One had
    been an error, which on a model that thinks by default would have failed a
    turn whose answer was readable. A turn of thinking alone, with no text and
    no tool call, now raises as an empty response rather than reading as a
    finished answer that said nothing; on a schema-constrained request it is a
    missing body, which Parse retries. A turn cut short before it finished, at
    `max_tokens` or the context window, is reported under that reason instead,
    and is never retried as a schema mistake: asking again would stop in the
    same place. Only a truncation at `max_tokens` had been told apart before,
    and a schema request answered with no blocks at all now gets Parse's one
    retry too, like one answered with thinking alone. The fake backend applies
    the same rules.
  - Over 100,000 prompt tokens, cache reads and writes included, Haiku 5.5
    bills the whole call at five times its rates. The rate table models that
    second rate card, so a long call is never priced at the short rate the cost
    ceiling reads. All rates were checked against the published prices on
    2026-12-01.

### Fixed

- **A guest could be offered a place that does not take a stay that long.** Scout read the
  shortest stay a host allows and not the longest, which 4,998 of London's 92,638 listings
  put under 14 nights. The length of stay a guest gives is now held against both, in
  searches, counts, statistics, exact search and what may be offered, in both modes. Loosening
  the filter on the shortest stay does not bring back a place that does not take the stay, and
  one that states no longest stay is kept. The new column, `maximum_nights`, is not in Brindle's
  index, so a search with that tests it after the ranked scan. A listings file without it is now refused, and
  a value that cannot be read is stored as unknown and counted. On a database loaded before
  this, `scout ask` refuses to run until `scout data migrate` has. It then answers as before
  until the column is filled in, with `scripts/fill_longest_stays.py --write`.
- The name scrubber kept the first name of a list that opens a sentence ("Anna, Ben and
  Theo were lovely", "the kids: Anna, Ben"). Reviews that are shown or quoted change at
  once. Documents embedded before this change only when `scout data docs` and `scout data
  embed` run again. Those rewrite only the listings whose text changed, and `scout ask` refuses
  to run in between.
- The agent's closing words contradicted its own run: it said it had loosened no
  filter when it had, and that Scout has no filter for a workspace when it does. Each
  search result now names the request's filters that search let go, the agent is told
  of amenities the request only hints at, and its instructions no longer ask it to
  list what it changed. The trace has a `Searched` line, written by code, that does.
- A search could say that nothing matched when something did. When few listings
  match, the index's walk often ends before it has reached them: on London it
  returned 4 of 8 on average for one filter set, and usually none of 1 for another. When the index
  returns fewer than the limit, a search with it now reads every row, so a short result is
  every listing that matches. A search whose index fills the limit
  never pays for it. `index_rows` and `exact` on each attempt keep the index's own
  answer apart, and `SCOUT_EXACT_WHEN_SHORT=false` turns the check off to measure it.
- Parse turned a purpose into a required amenity ("a first trip with a newborn" into
  a crib) and reported a quality as something Scout cannot search for ("near the
  water"). The answer now has a field for amenities a request only suggests, which
  never become filters, and a label on each unsupported ask, so that code can leave
  out a quality the search does cover. No recorded answer has needed that label yet,
  so it is tested on scripted answers. A pet still asks for a place that allows
  pets. On the same checks the thirteen older queries went from 11 met to 13.
- Parse repeated in its semantic query numbers its filters already carried, turned
  some qualities into amenity filters, and reported others as unsupported. The
  prompt is clearer about all three, and a check now catches repeated numbers. On
  that stricter check the eleven original queries went from 5 met to 9. The
  repeated numbers are gone. The other two mistakes are fewer but not gone: of two
  queries the prompt was not adjusted for, one still makes both.
- **No real Parse call could succeed.** The API refused Parse's response schema
  ("Schema is too complex") after about 170 seconds of compiling it, past the
  client's 30-second limit, so `scout ask` would have timed out on every query.
  Sixteen filters could each be left out, and the compiler's work roughly
  doubles with each. Every field is now required, with an unset filter written
  as `null` and an unset list as `[]`, and the full London schema is accepted in
  under two seconds. The prompt says so, and adds that an unset yes/no filter is
  never `false`, and which names are room types rather than property types. No
  scripted test could have caught it: the fake backend compiles nothing.
- The bug-report template asked for `scout ask --json` as it is, which would
  have carried up to `candidate_pool` (100 by default) host-written listing
  titles into a public issue, along with every listing's ids. 0.58% of all
  listings carry the host's first name in the title (counting individual hosts,
  `docs/DATA.md` § 4). Airbnb's id leads straight back to the listing, and so,
  given the snapshot date, does Scout's own, which follows the same order on a
  fresh load. `scout ask --redact` now leaves names and both ids out of the
  trace and the JSON, and the bug-report and PR templates ask for it. The JSON
  redaction is built from one allowlist over the whole document, so it fails
  closed. A key the output gains later, at any depth (a tool call's listing id,
  an answer quoting a title), is left out until it is classified, as are values
  of unexpected shapes, coordinates, and search text the agent writes after
  reading titles. The privacy audit attacks it with exactly that output. The
  plain trace leaves out names and coordinates, and a test guards it against a
  run carrying all three kinds of identifying data. An earlier version of this
  fix gave reporters `jq` and Python commands that deleted the known fields;
  they would have passed the agent loop's listing ids straight through. DATA.md
  § 4 records the decision: titles are shown in the terminal and kept out of
  anything posted publicly, which keeps names out of the issue but is not
  anonymisation.
- A real response could not be priced. The API names the snapshot that served
  a request, `claude-haiku-4-5-20251001` for a request sent to the
  `claude-haiku-4-5` alias, and the rate table was keyed on aliases alone. So
  the first real Parse call would have been billed and then failed with
  `UnknownModelError`. A dated snapshot is now priced at its alias's rate.
  Only an exact `-YYYYMMDD` suffix is stripped, and a model with no rate still
  raises. No test had caught it because the fake backend echoes the requested
  model.
- A filter bound on a `float4` column dropped the listings exactly on it.
  `price_gbp`, `bathrooms`, `rating` and `location_score` are `float4`, a
  Python float binds as `float8`, and the comparison widens the column first: a
  rating stored as 4.7 became 4.69999981 and failed `rating >= 4.7`. On the
  London snapshot "4.7 or above" excluded all 577 listings rated exactly 4.70
  (46,434 matched instead of 47,011), and "4.95 or above" all 929 rated 4.95 --
  silently, since every returned row still satisfied the filter. A bound on one
  of those columns is now rounded to single precision before it is bound, as
  the stored values were, in the ranked search and the count form alike. The
  statement and its plan are unchanged. Rounded in Python rather than cast with
  `::real`, because the cast raises outside single precision's range, and a
  ceiling of 1e39 would end a run as a database error instead of meaning "no
  ceiling". A test ties the rounded columns to the table's `float4` columns.
- `filters_to_sql` raised `ValueError: The truth value of an array ... is
  ambiguous` when handed a numpy array as the query embedding, which is what
  sentence-transformers returns: its emptiness check tested the array's truth
  value. It tests the length now. It never failed in use: Scout's own encoder
  wrapper already converts to lists, and so does the vector check the search
  path runs first, so this guards a caller that passes the library's output
  directly.
- Parallel worktree sandboxes were not actually isolated, and the symptom was
  nothing at all. `tests/integration/test_brindle_pushdown.py` resolved its DSN
  from `os.environ` with a hardcoded `localhost:5433` default, and `os.environ`
  does not read the `.env` a sandbox writes — so inside a worktree the eleven
  checks of the project's central premise reached for whatever sat on the default
  port. With a sibling or the main clone there, the fixtures `DROP` and `CREATE`
  a table in that database; with nothing there, all eleven skipped while the
  sandbox's own Postgres sat healthy and unused. They now resolve the DSN through
  settings, which honours both `.env` and the environment variable CI passes, and
  a unit test fails if any integration module, conftest included, reads the
  environment directly or carries a literal connection string. The DSN is
  resolved in the fixture rather than at import, like every other integration
  module: at module level a settings `ValidationError` surfaced during
  collection and aborted the whole pytest session instead of failing one file.
  Going through settings does not delete the `localhost:5433` default, and
  pydantic finds `.env` relative to the working directory, so this holds for a
  suite run from the worktree root — which is stated in the test rather than
  assumed.
- `scripts/worktree.sh` could not create a working sandbox for any task in this
  repo. It built the Compose project name as `scout-$slug`, Docker Compose
  refuses an uppercase project name, and every task slug starts with `T-`, so
  `scripts/db.sh up` died on `invalid project name`. The name is lowercased now,
  so `new` refuses a slug that differs from an existing sandbox, worktree or
  branch only in case. Otherwise two sandboxes would share one database, and
  removing either would delete the other's. A slug may no longer contain a `.`,
  which Compose refuses as well. Teardown no longer reports success it cannot
  back up: it says when it found nothing to stop, and when `docker compose down`
  fails or Docker is unreachable it stops before deleting the worktree, whose
  `.sandbox/env` is the only record of what to clean up.
- Port allocation now also skips any port a sibling sandbox has already claimed.
  The kernel hands out a free port and the socket closes again before Compose
  binds it, so a second sandbox could be given the same port in the hours before
  the first started its database. Two `new` calls in the same instant can still
  race, since nothing locks between choosing a port and recording it.
- An empty `ANTHROPIC_API_KEY` now counts as no key at all. `ANTHROPIC_API_KEY=`
  in a `.env` parsed as an empty string rather than as unset, which satisfied
  every `is None` check: `scout doctor` reported "environment looks good" while
  pointed at the real API with an unusable key, and the failure would have
  surfaced as an authentication error on the first billed call instead of at
  startup. `.env.example` also shipped `SCOUT_LLM_BACKEND=anthropic` with a key
  placeholder, so copying it opted a fresh checkout into spending money; it now
  ships the fake backend and an empty key, matching the rule that switching is a
  deliberate act.

### Notes

Nothing is claimed as working beyond what the tests above assert. The README
says how good the results are only once a single real run can fill it in.
