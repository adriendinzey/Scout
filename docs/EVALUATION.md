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

**Relevance is judged separately: by me, the project's author, for 10 queries, and by
Claude for 61.** What is judged is up to ten listings per query, the nearest that match its
expected filters, found by exact search. So relevance is judged against what is in the
corpus rather than from imagination. They come in an order unrelated to rank, and neither
rank nor distance to the query is shown. Every label records whether a person or Claude
made it.

| Judged by | Queries | Listings | Relevant |
|---|---|---|---|
| Me | 10 | 99 | 61 |
| Claude | 61 | 536 | 355 |
| Nobody: nothing matches the filters | 4 | 0 | |

One listing of my ten queries is left unjudged, because nothing in the data settled it.

- **I judged in conversation with Claude**, not with `scout eval label`. Claude laid out
  each listing's facts, what its reviews said and, for the last five queries, its main
  photo. So my labels rest in part on what Claude chose to tell me.
- **Claude judged the other 61 afterwards**, by the readings and rules in
  [`eval/README.md`](../eval/README.md), most of which come from how I had judged. For each
  request it first wrote down who is asking and what they would need.
- **Claude judged from a summary of each listing**: its facts, the amenities that seemed
  likely to matter, the opening of its description and up to two later sentences, up to
  four sentences of its reviews, picked by keywords Claude chose for each request, up to
  three complaints, how far it is from places nearby, and its main photo, which loaded for
  507 of the 532 listings.
- **Another Claude session reviewed the labels, and found that such a summary can miss
  evidence.** For the 19 queries that turn on evidence, Claude then searched the full
  description, the amenities and every review of the 109 listings it had refused, by
  keyword. Six labels changed to relevant: a guest had stayed at one with a wheelchair, and
  at five the summary had left out the exercise equipment, which Scout counts as a gym. The
  listings Claude had accepted, and its 78 refusals in the other 42 queries, were not
  searched again in that way.

**How far to trust Claude's labels.** On seven of my ten queries, Claude wrote its own
answers down before it saw mine:

| | Same answer | "Relevant" every time would have scored |
|---|---|---|
| All seven queries | 53 of 69 listings (77%) | 42 of 69 |
| The last five, once it had photos | 43 of 50 (86%) | 30 of 50 |

- **It varies by query.** In order they were 6 of 10, 4 of 9, 10, 6, 10, 10 and 7 of 10. On
  three of the seven, "relevant" every time would have done better.
- **No person has checked the 61.** I corrected Claude after each of the seven, so 86%
  is what it reached on five queries, and not a measured accuracy for the rest.
- **It is stricter than I am.** Of the 16 it got wrong, 12 were listings I accepted and it
  did not.
- **The two judges were not independent.** The summaries I judged from were written by
  Claude, and for six of the seven queries it had already written down an answer.
- **On two of the seven it answered twice, and the second answer is the one counted.** Once
  I had said what the words meant, and once it had seen the photos. Both times it answered
  again before it saw my answers. Counting its first answers gives 53 of 69 as well, and
  41 of 50 for the last five.
- **Claude is also what is being tested.** The agent and the answers are Claude's, so its
  labels may favour what Claude tends to pick. Any figure that rests on labels will be
  reported for my ten queries and for Claude's 61 apart, and the second will never be
  called a person's judgement.

**Two reference phrases changed while I was judging.** On 2026-12-26 I saw the ten listings
"arty place in Hackney" brought up, and said that "somewhere arty" means the neighbourhood
first. For `nine-nights-total` I said that "light" means the opposite of heavy and not
daylight. Both phrases now say so, and the labels are for the listings the new ones bring
up. No score existed, and neither query's words nor its filters changed.

**Who wrote the queries.** Claude drafted them and their expected filters on
2026-12-24, before anything had been scored on them. On 2026-12-25 another Claude
session was given only the 75 texts and the Parse rules, and wrote its own answers:
its filters matched on all 75, and so did every ask that must be reported. That shows
the answers follow from the rules. It does not show that real guests ask like this,
and no person has reviewed the whole set. Claude also parses the queries, so the set may
favour phrasing Claude handles well. Parse accuracy should be read with that in mind.

**Four of the queries were used for tuning, by mistake.** On 2026-12-26 the first real
answers were asked for, twice, on five requests. Four were queries of this set:
`hackney-four-nights-total`, `north-london-family`, `lambeth-for-three` and
`croydon-family-run-on`. Reading those answers changed how answers are written:

- the evidence for a reason comes back in a fixed shape that code checks, in place of the
  API's own citations, and the model is asked to think less;
- the prompt asks for a choice of up to three, for claims only the evidence supports, for
  the request as the guest put it, and for whatever the same guest said to soften a drawback;
- code prints which of the amenities asked for each listing has.

No search, filter, limit on the agent or Parse prompt was changed because of them, so parse
accuracy and retrieval are not affected. **A score for the answers themselves would be, on
those four**, and has to be reported without them or say so. I judged three of the four, so
seven queries with a person's labels are left for scoring answers. No query's words or
filters were edited.
`scripts/answer_check.py`, which had offered the set as a source of requests, no longer
does. The requests now used to look at answers are in `scripts/whole_runs.txt`,
`whole_runs_2.txt` and `whole_runs_3.txt`, written for that and unlike any query here. The first ten have changed
the prompt in their turn, so each round needs new ones.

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

**Where precision says little.** In 27 of the queries every ask is a filter. I had
expected any listing shown for them to be a fair answer. Claude, which judged the 24 of
them that match anything, accepted 145 of 181. It refused the rest for being dirty,
unfurnished, far too big or let only for months at a time, for instance. In 27 of the 71
judged queries fewer than five listings are relevant, so precision@5 cannot reach 1 on
the labels as they stand, and in two of them none is, so they cannot tell methods apart.
Both groups are reported apart from the rest. So are small kinds, as counts ("3 of 4")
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
| **Brindle** | Predicate pushed into the index, run with `SCOUT_EXACT_WHEN_SHORT=false` so that nothing exact is counted as its work |
| **pgvector post-filter** | HNSW `ORDER BY ... LIMIT k`, filter applied after |
| **pgvector iterative** | `hnsw.iterative_scan = relaxed_order` |
| **Exact** | Sequential scan, same `WHERE` and `ORDER BY` — **ground truth for recall** |

The longest stay a listing takes is not in the index, so for a query with a length of stay
that one condition is applied after the scan by every method but the exact one.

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
  limit share means the limits are doing the model's job for it. "Finished" does
  not mean enough was found: the agent can decide to stop with too little, and
  fixed mode finishes when its rules leave nothing to loosen. So runs that
  finished with fewer than 5 results are reported separately, for both modes. This
  does not apply to the `--no-relax` control. It is allowed one search, so a thin
  run there usually records the search limit.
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

Fixed mode spends database time where the agent spends tokens: before each
relaxation, one exact count per filter it could loosen. So queries per run are
reported beside the table as well, read from each run's recorded attempts (one
query per branch of a search, and one more if every listing was then checked) and tool
calls (one per count). A call the clock cut
off leaves no record, so for a run that timed out the figure is a floor.

Two differences other than who decides bear on the result, one in each direction:

- Fixed mode is exempt from the agent's budgets: 10 tool calls, 4 searches and the
  cost ceiling. On a thin request its counts alone have a median of 10. The two get
  the same number of searches only while `SCOUT_MAX_SEARCHES` is one more than
  `SCOUT_MAX_RELAXATIONS`, as the defaults are, so an evaluation run has to keep them
  that way.
- Fixed mode gives up the area, the kind of place or the length of stay only as a
  last resort, which lowers its "share ending with ≥ 5 results" and so favours the
  agent on that column: in a check on 150 thin requests, 135 reached five matches
  with the rule and 141 without it (`docs/ARCHITECTURE.md` § 2).

### Prompt regression (runs in CI)

A small set of queries with their expected parsed filters, checked against
**recorded** Claude responses with the backend faked — no network, no key, no
cost. A change to the Parse prompt, the grounding block, or the filter schema that
breaks the mapping fails the build rather than being discovered in an eval run
weeks later.

Twenty-one queries are recorded, each with an expectation written before it was
first answered. A recording keeps the request it answered and is replayed against
no other, so a change to the request fails until the answers are recorded again,
which is an operator action (`docs/DEVELOPMENT.md` § 7). A recorded answer that
misses its expectation is listed in the test as a known miss and runs as a strict
expected failure.

Five recordings have been made on Claude Haiku 5.5. The first two, on 2026-12-03,
each led to changes to the prompt, and the third, on 2026-12-24, follows the second
of those. The last two, on 2026-12-25, are described after it. Queries the prompt had not been adjusted for are scored apart, because a
prompt can be fitted to the queries it was corrected on:

| | Second recording | Third recording |
|---|---|---|
| The thirteen queries recorded before | 11 met | 13 met |
| Eight unseen queries | not asked | 7 met |

Both columns use today's checks. When the second recording was made it scored 10 of
13. The eleventh is "for 2 nights in June, under £200", which was answered as £100 a
night both times. The expectation had said £200 a night until the project's owner
decided that a price given with a length of stay is a total. That query was settled
by a decision, not improved by the prompt. The prompt now states the rule, and all
three unseen queries about prices met it.

"Unseen" has one qualification. Before any of the eight was answered, a review
reworded one of them, let two expectations accept a second word, and had the price
rule say "length of stay" instead of "number of nights", citing the query about a
week. The new words are the ones the decision was made in, but that query was in
view when they were chosen. Without it, 6 of 7 met.

What changed the other two answers:

- **A purpose no longer becomes a filter.** The answer has a separate field for
  amenities a request only suggests. On four queries, two of them unseen, the model
  put Crib or Dedicated workspace there, and none became a filter.
- **A quality is no longer reported as unsupported.** Each unsupported ask now
  carries a label, and code leaves out one labelled a quality that the semantic
  query covers. No recorded answer used that label, because the model stopped
  listing qualities at all. That code is therefore tested on scripted answers only.

The miss is "somewhere lively near King's Cross station with two bedrooms". Its
filters are right, but the semantic query says "two bedrooms" again. One answer also
got worse without missing its expectation, which allows either reading: "penthouse"
is no longer reported as something Scout has no filter for, though it is still
ranked on.

**A flat or a house, in words and then in code.** On 2026-12-25 the owner decided that
a flat, an apartment or a house means an entire place, and a room in one a private
room. The fourth recording only said so in the prompt. Asked for "either a flat or a
house", the model kept the words and set no room type. For the fifth, the answer
gained a label for the kind of home, and code sets the room type from it where the
model set none.

| | Third | Fourth: the rule in words | Fifth: a label, and code |
|---|---|---|---|
| Queries that met their expectation | 20 of 21 | 18 of 21 | 19 of 21 |
| Of those, the unseen ones | 7 of 8 | 6 of 8 | 8 of 8 |
| Queries with every filter right | 21 of 21 | 20 of 21 | 21 of 21 |

On the fifth, all 21 labels are right, including "near Somerset House", which names a
landmark and no kind of home, and "penthouse", which is not one of the three words. In
all three queries about a flat, a house or a room in one, the model again set no room
type, and the code did. Both misses are in the text to rank by: one repeats "six", and
one reports the British Museum as unsupported but drops it from that text. The two
misses of the fourth recording that were not about a flat did not come back, and
nothing was changed for them.

The queries are not the same in every column. The approved cost of a run covers
twenty-one, so five new ones took the places of five that asked the same as another
query and had met their expectation. Only two of the eight unseen queries were
answered for the first time in the fifth recording. Reviews reworded the rule, and
what some of the new queries allow, before each recording and not after.

Each column is a single run, so a difference of one or two answers may be chance.

The same recorded-response approach covers the agent loop's shape: a scripted
sequence of tool-use turns asserts that the loop executes them, enforces its
limits, and still ends normally.

## 4. Keeping it cheap

The eval is the most expensive thing Scout does — 50–100 queries × several
variants, repeated whenever something changes. Three things keep that affordable:

1. **Batch API** — the eval is asynchronous by nature, so it runs at **half price**.
2. **Prompt caching** — the Parse grounding block is byte-identical across every
   query in a run, and so is the effort level, which the API renders into the
   prompt. That pays only where a prefix clears the model's minimum cacheable
   length, 512 tokens on `claude-haiku-5-5`. Parse's prefix was 4,934 tokens on London
   on 2026-12-26. It caches: on 2026-12-03, when it was 3,790, the last four of five
   searches in a row read all of it back. The agent's does too. In its first two real runs, every turn after the
   first read the whole prefix from the cache, 6,395 tokens in one and 6,661 in the other.
3. **A recorded run set** — reported figures come from a saved run, so writing up
   results does not mean paying to re-run.

The harness is not built yet. It will estimate projected spend **before** it starts and
refuse to exceed `SCOUT_MAX_RUN_COST_USD`. Within a run, each query is separately capped by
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
