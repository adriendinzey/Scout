# Scout — Evaluation

The project is not done until this produces numbers. This document is the method;
the results live in the README, drawn from one named run.

---

## 1. Rules that make the numbers mean something

- **One run set.** Every figure in a report comes from a **single named run**,
  recorded with: the Brindle commit, pgvector version, embedding model, city and
  snapshot date, machine, and the full settings object.
- **Reproducible.** One command runs the whole eval and writes the report.
- **Honest.** Losses are published alongside wins. If Brindle does not beat
  pgvector on real queries, the report says so in the same typeface.
- **No moving the goalposts.** The eval set is written before the numbers are
  seen. Queries are not removed because they score badly — a hard query that
  Scout fails is a finding.

## 2. The eval set

75 queries in `eval/queries/queries.toml`, covering different filter combinations
and difficulties. Each carries:

- **expected filters**, and the asks that must be reported as unsupported — for
  parsing accuracy;
- **a reference semantic query** — so retrieval methods can be compared on fixed
  filters and text, without Parse and at no API cost.

**Relevance is judged separately, by a person.** `scout eval label` shows the ten
nearest listings that match a query's expected filters, found by exact search, so
relevance is judged against what is in the corpus rather than from imagination.
The judge sees no rank and no distance, and the order is unrelated to either. No
model writes a label. **No labels exist yet.**

**Who wrote the queries.** Claude drafted them and their expected filters on
2026-12-24, before anything had been scored on them. On 2026-12-25 another Claude
session was given only the 75 texts and the Parse rules, and wrote its own answers:
its filters matched on all 75, and so did every ask that must be reported. That shows
the answers follow from the rules. It does not show that real guests ask like this,
and no person has reviewed the set. Claude also parses the queries, so the set may
favour phrasing Claude handles well. Parse accuracy should be read with that in mind.

`scout eval check` compares the set with the loaded database: every name a filter
uses must exist, and a query meant to have few matches must have one to four.

**Tricky cases are included deliberately**, not avoided:

| Kind | Why it is in the set |
|---|---|
| Disjunctions ("Hackney or Islington") | Exercises the fan-out path Brindle cannot push down |
| Unsupported constraints ("free in June") | Must be reported, not silently dropped |
| Contradictory requests ("cheap luxury penthouse under $40") | The loop should give up gracefully and say why |
| Very few true matches | The case the loop exists for — does the agent notice, and what does it do about it? |
| Quality filters over sparse data ("well reviewed") | Exposes the NULL-excludes-everything trap |
| Exclusions ("anywhere except central London") | There is no filter for "not"; the trap is searching the very place named |
| Character only ("lots of plants, big windows") | Nothing to filter on, so ranking does all the work |
| Character beside filters ("high ceilings, for 3 in Lambeth, under £160") | The ordinary request: the filters hold, and ranking has to do the rest |
| Priced stays and other currencies ("£1,440 for nine nights") | The number in the query is often not the number in the filter. Some give a nightly price beside a stay, as controls |
| Typed in a hurry ("50 quid a nite tops") | Real requests are not written like documentation |

**Storage:** queries and expected filters are committed — they are original text.
**Relevance labels are gitignored**: they reference listing IDs from one snapshot,
so they are neither portable nor ours to publish.

**A label file records "not relevant" as well as "relevant".** A listing in neither
list is *unjudged*, and a metric has to report those apart rather than count them
as misses: the agent can return a listing the judge was never shown, and scoring
that as a miss would measure the labeling, not the agent. A label file is refused
if the query's wording or the loaded snapshot has changed since it was written.

**The first round of labels cannot score the agent by itself.** It covers listings
that meet a query's expected filters. A mode that loosens a filter returns others,
so unjudged listings would fall mostly on the modes that search again, which is the
behaviour being compared. Parse also words its own semantic query, which can rank
differently from the reference. So before precision is computed for a mode, the top
five it returned in the saved run are added to what is judged, without showing which
mode found them. `scout eval label` cannot take those yet. Precision is then reported
with the number still unjudged, and as a range: those counted as misses, and as hits.

**Where precision says little.** In about a third of the queries every ask is a
filter, so any listing shown for them is a fair answer and precision will be close
to 1 for every method. Queries with fewer than five matches cannot reach 1. Both
groups are reported apart from the rest. So are small kinds, as counts ("3 of 4")
rather than percentages.

## 3. Metrics

### Parse

- Per-field accuracy against the labeled filters.
- Rate of invalid JSON **before** the retry.
- Rate of hallucinated columns or values — inventing a neighbourhood that does not
  exist is a different and worse failure than getting a price bound wrong.

### Retrieval

Run with the **parsed filters held fixed**, so every method faces the same
predicate. Comparing methods on different predicates measures nothing.

| Method | What it is |
|---|---|
| **Brindle** | Predicate pushed into the index |
| **pgvector post-filter** | HNSW `ORDER BY ... LIMIT k`, filter applied after |
| **pgvector iterative** | `hnsw.iterative_scan = relaxed_order` |
| **Exact** | Sequential scan, same `WHERE` and `ORDER BY` — **ground truth for recall** |

Reported: **recall@10** against exact, **precision@5** against the labels, and
**p50/p95 latency split into cold and warm**.

> Cold and warm are reported separately because a Brindle connection pays a
> one-time index-decode cost. Quoting only warm latency would flatter Scout;
> quoting only cold would flatter the baselines. Both, always.

### Agent behaviour

Read from the stored run steps, so these are counts of what happened rather than
impressions of it:

- **Tool calls per query**, and **`search_listings` calls per query** — mean and
  distribution.
- **Which tools get used at all.** A tool the model never calls is either badly
  described or not worth its schema tokens.
- **How runs end:** Claude finished · tool-call limit · search limit · cost
  ceiling · timeout · error. A healthy distribution is mostly "finished"; a large
  limit share means the limits are doing the model's job for it.
- **Invalid tool arguments** — rate of calls rejected by the input model or by the
  guest-count rule, before and after the model's self-correction.
- **Repeated identical calls** — rate of calls served from the repeat cache.

### Agent versus fixed

The whole eval set is run in **both modes**, plus `--mode fixed --no-relax` as the
"no loop at all" control. Same queries, same parsed filters, same corpus:

| | share ending with ≥ 5 results | precision@5 vs labels | p50 / p95 latency | tokens / query | **USD / query** |
|---|---|---|---|---|---|
| `--mode agent` | | | | | |
| `--mode fixed` | | | | | |
| `--mode fixed --no-relax` | | | | | |

That last column is the point of the comparison. An agent that buys two points of
precision at triple the cost and double the latency is a trade-off to state, not
an unambiguous win — **and if `fixed` wins on quality and costs less, the README
says exactly that**, in the same typeface as anything favourable.

### Prompt regression (runs in CI)

A small set of queries with their expected parsed filters, checked against
**recorded** Claude responses with the backend faked — no network, no key, no
cost. A change to the Parse prompt, the grounding block, or the filter schema that
breaks the mapping fails the build rather than being discovered in an eval run
weeks later.

Thirteen queries are recorded, each with an expectation written before it was
first answered. A recording keeps the request it answered and is replayed against
no other, so a change to the request fails until the answers are recorded again,
which is an operator action (`docs/DEVELOPMENT.md` § 7). A recorded answer that
misses its expectation is listed in the test as a known miss and runs as a strict
expected failure.

Two recordings have been made on Claude Haiku 5.5, on 2026-12-03. After the first,
the checks were made stricter and the prompt was adjusted for the mistakes it
showed, so the two are compared on today's checks:

| | First prompt | Adjusted prompt |
|---|---|---|
| The eleven original queries | 5 met | 9 met |
| Two queries the prompt was not adjusted for | not asked | 1 met |

Each side is a single run, and a dependency update shortened the request's name
lists in between, so the prompt may not deserve all the credit. On the second run
no answer repeats a number. A quality still becomes a filter or is reported as
unsupported on one new query, and "near the water" is still reported on an original
one. One answer got worse: "for 2 nights in June, under £200" is now read as a
total, which the query allows and the expectation does not. Two search phrases also
lost words other than numbers, such as "in Camden". The filters still carry those,
so no result breaks one, but ranking has less to work with.

The same recorded-response approach covers the agent loop's shape: a scripted
sequence of tool-use turns asserts that the loop executes them, enforces its
limits, and still reaches an answer.

## 4. Keeping it cheap

The eval is the most expensive thing Scout does — 50–100 queries × several
variants, repeated whenever something changes. Three things keep that affordable:

1. **Batch API** — the eval is asynchronous by nature, so it runs at **half price**.
2. **Prompt caching** — the Parse grounding block is byte-identical across every
   query in a run, and so is the effort level, which the API renders into the
   prompt. That pays only where a prefix clears the model's minimum cacheable
   length, 512 tokens on `claude-haiku-5-5`. Parse's prefix measured 3,790 tokens
   on London, before a later edit added about 120, and it caches: of five real searches in a row, the last four read
   all of it back. The agent loop's longer prefix is expected to cache too, and
   every priced call records its node and its cache-read tokens, so its first
   real run settles that.
3. **A recorded run set** — reported figures come from a saved run, so writing up
   results does not mean paying to re-run.

The harness estimates projected spend **before** it starts and refuses to exceed
`SCOUT_MAX_RUN_COST_USD`. Within a run, each query is separately capped by
`SCOUT_MAX_QUERY_COST_USD`, priced from real token counts as the loop runs — so a
single pathological query cannot eat the run's budget, and the report shows how
many queries hit the ceiling.

## 5. What the report contains

- The run manifest (§1) — without it the numbers are not reproducible.
- Each metric in §3, with the sample size beside it.
- **Total cost of the run, and cost per query**, per mode.
- Index build times and the measured per-backend memory.
- A plain-language summary including anything that went **against** the
  hypothesis.
