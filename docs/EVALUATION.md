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
| Disjunctions ("Hackney or Islington") | Runs a statement for each area and merges what they find |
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

`scout eval retrieval` runs the same searches several ways and compares what each finds and
what it costs. **The results are in [RETRIEVAL_RESULTS.md](RETRIEVAL_RESULTS.md): with Brindle 0.5.0 and
pgvector 1.0.0, pgvector's iterative scan wins. With 0.0.1 and 0.8.0 it was a trade-off.**

It takes the 71 queries that match anything, with their **expected filters** and reference
phrases, so every method searches the same rows for the same vector under the same
conditions, and no model is called. Each is asked for its ten nearest listings. Seven of the
71 have no filter, and only show how well each index ranks.

**Two pairs of versions, one after the other.** The first run was on Brindle `025b1315` (0.0.1, 17
September 2026) and pgvector 0.8.0 (30 October 2024). Scout has since moved to Brindle 0.5.0 (28 December
2026) and pgvector 1.0.0 (8 December), which is faster on some processors when built to run on any. A new
version of one against an old version of the other would be unfair, so they moved together, and the second
run, on 31 December 2026, is on that pair. The page gives each version's commit and date.

**Decided before any run on the London listings, on 30 December 2026:**

- **The main comparison is Brindle against pgvector's iterative scan,** both at `ef_search` 100,
  on three things together: what is found, warm time and cold time. It is what pgvector offers
  for a filtered search, at its own defaults. Filtering afterwards is the easier rival, and a
  headline about it would flatter Brindle.
- **"Brindle wins" only if it is clearly better on one of the three and clearly worse on none.** The
  same goes for pgvector. Better on one and worse on another is a trade-off, and no clear
  difference is unclear. Clearly means that the 95% interval leaves out zero.
- **The run that counts is the first that finishes,** on the indexes as they are, with the default
  number of rounds. A run that stops is mentioned with its reason. Nothing is built again or
  repeated because of a result.
- **Then the newer pair is measured with the same code, and published whatever the first run
  shows.** Its indexes have to be built again, because Brindle's format changed.

**What the second run will not share with the first,** written on 31 December 2026, before it. The code of the
comparison is the same. It calls Scout's own code for Brindle's statements, and that changed:

- **Brindle's statements ask for listings with an embedding,** and pgvector's do not. Every London listing has
  one, so it changes no answer. It is tested on the rows a scan returns, so **it can only cost Brindle time.**
- **The table is written again when the database moves,** without the room that updated rows had left in it. Every
  method that reads the table may be faster for that. PostgreSQL itself goes from 17.11 to 17.12 with the image.

So the methods are to be compared within one run, as the page does. **The milliseconds of the two runs are not
to be compared with each other.** What each finds can be, but not on the two lines where Postgres chooses:
the size of the table changes which plan it picks, and so what those two find.

| | Method | What it is |
|---|---|---|
| **Each vector index by itself** | Brindle | The statements Scout sends when it searches with that index, with the filter tested inside it |
| | pgvector, filtered afterwards | Its HNSW index, with the filter tested on what one scan returns. pgvector's default before 1.0 |
| | pgvector, iterative scan | The same, going on until ten pass (`hnsw.iterative_scan = relaxed_order`), then put in order. pgvector 1.0 goes on by default, in a stricter order that it says finds less |
| | pgvector, iterative, no cap | The same with the most rows and memory it accepts, where the default stops at 20,000 rows |
| **No vector index** | Exact scan | Every listing that meets the filter is compared. It is **the truth recall is measured against**, and a contender. A search sends this same statement since 31 December 2026, because of these results |
| | Exact scan, filters indexed | The same answer, reached through ordinary PostgreSQL indexes on the 29 filter columns |
| **Postgres choosing, with the filters indexed as well** | Brindle, and pgvector's iterative scan | For each search Postgres picks the vector index, the ordinary ones or a full scan |
| **Scout set to search with Brindle's index, for a search of ten** | Brindle, then exact if short | An exact scan follows a search that comes back short (`docs/ARCHITECTURE.md` § 4). Both published pages call this "What Scout runs", as it was then |

**What is reported**

- **Recall@10:** the share of the true ten nearest that came back. A query with fewer than ten
  matches is scored on those. So a method that returns too few loses recall for it, and how
  often that happened is printed beside it.
- **Time, p50 and p95, cold and warm apart,** from sending a statement to its last row, added up
  where a method needs several. Cold is the first search on a new connection. Brindle 0.0.1
  decodes its whole index then, so warm figures alone would flatter it, and cold
  ones alone its rivals. Both are always given. 0.5.0 decodes nothing.
- **What a connection holds in memory** once it has searched. Brindle 0.0.1 keeps
  a copy of its index for each connection. 0.5.0 and pgvector do not.
- **Precision@5** against the labels, for the queries a person judged and for Claude's apart,
  with the most that any method could have scored. A listing nobody judged is never counted as
  a bad one: the score is then a range. No difference in precision is claimed.
- **Differences between Brindle and each of the others,** on average over the queries, in what is
  found and in warm and cold time. Each has a 95% interval (a paired bootstrap over the queries),
  and one method is said to do better only when that leaves out zero. A few slow queries can carry
  an average, so the number of queries it holds on is beside it.
- What is found and the warm time **by how many listings match**, and at **`ef_search` 40 to
  1,000**, which run from pgvector's default to the most it accepts.

**Choices that could tilt the result.** Brindle is my own project, so each of these is written
down with whom it could favour:

| Choice | Why, and which way it tilts |
|---|---|
| **In the first group Postgres is steered to the vector index.** | Left alone, it may answer a search that few listings pass by reading the table, which finds everything. To count that as an index at work would flatter the index, and to leave those searches out would hide where the methods differ most. Steering makes an index look worse than it is in use, and that falls on the one Postgres would choose less often. So the page says how many searches Postgres answers from each index when left alone, and the third group lets it choose. **Being chosen more often is not a merit:** before 0.4.0 Brindle prices a search without looking at `ef_search` or at how few listings match, so Postgres takes it nearly every time. A search it will not answer from an index even when steered is left out of every row, because rows over different searches do not compare, and the page counts those too |
| **The third group has ordinary indexes on the filters.** | That is pgvector's own first advice for a filtered search. It favours pgvector over a database set up as Scout's is, at the price of 29 more indexes. They cover the columns Brindle's index does, so nobody picked them to suit the queries |
| **"Either of two areas" is one statement for pgvector and one for each area for Brindle,** up to four. | It is how Scout searches with Brindle's index. Version 0.0.1 cannot test a list in its index, and past four areas its list was tested afterwards. 0.5.0 can, and there one statement might do better. Scout went on sending one for each until the second run was made, so that both runs treat it alike. pgvector tests a list as easily as one value, and somebody using it would write one statement. It favours Brindle on what is found, since it gets up to four times the search effort, and pgvector on time, since Brindle's counts every statement. Those queries have a column of their own |
| **Both indexes at the same `ef_search`.** | It does not mean the same amount of work for both. That is why the page has the whole range, where recall can be read against time |
| **Two distances within 0.000001 count as the same.** | The extensions round differently, and the truth is computed with Brindle's arithmetic. Without this, a tie for tenth place could go Brindle's way |
| **PostgreSQL's just-in-time compilation is off for every method.** | PostgreSQL turns it on for plans it thinks expensive, and an index it was steered to looks expensive. It would add time to pgvector's side only, for plans PostgreSQL would not have chosen. Scout's own searches leave it on |
| **Vectors are stored in Brindle's type.** | pgvector's index holds its own copy, so its scans do not notice. But it converts the ten vectors it returns, which costs little, and where Postgres picks an exact plan it converts every one it compares, which costs a lot over thousands. **That counts against pgvector, mostly in the third group,** so no difference in time is claimed there. A table made for pgvector would not have it |
| **A table can keep its vectors outside their rows,** as London's does. | An exact scan has to fetch each one it compares from there, and is slower for it. Both vector indexes hold copies of their own. **That favours both indexes over the exact scans.** The page says how the table it measured stores them |
| **Both indexes are built on one core.** | It makes the two build times comparable. With Brindle 0.0.1, which can use no more, it favours Brindle: pgvector would normally finish sooner. From 0.4.0 on Brindle can use several too |
| **Neither extension is compiled for this processor.** | Both are built to run on any of its kind. Either may be faster when built for one |
| **Methods take turns, in an order drawn afresh for each query.** | An exact scan empties the processor's caches for whatever runs next, so none may always follow it |
| **An exact scan may use several processes,** as Postgres decides. | It is what a person would get. The page says how many. An index search uses one |
| **Scout's line is for a search of ten,** which is the agent's default. | Fixed mode asks for twenty, so with that setting it would fall short, and pay for the exact scan, more often than this line says. The exact scan is Scout's and not Brindle's. With 0.5.0 Postgres may read every listing by its own choice, and Scout then makes no second scan. This line would still count one, if fewer than ten match. The page says how many of the line's searches the index answered |
| **The longest stay is in no index,** so it is tested on what a scan returns. | Brindle, and pgvector filtering afterwards, can come back short for it. pgvector's iterative scan goes on until ten pass or it reaches its cap, so it mostly pays in time instead |

In each group the method that found the most is printed first, whichever it is.

**Not tried:** partial indexes, partitions or one ordinary index over several columns, all of
which pgvector's documentation suggests for some filters; other build settings than the ones
both indexes share; a table that stores pgvector's own type; an exact scan after a short
pgvector search, which would help it as it helps Brindle; several searches at once; and a
server that has only just started.

**It stops rather than measure something else:** when other work uses more than half a core, when
an index was not built over the listings that are loaded, when labels belong to another snapshot
or a query has none, when an exact method does not find the exact answer, when Brindle tests a
condition after its scan that belongs inside it, when Postgres ignores the ordinary indexes, when
too many listings are as near as the tenth to say which ten are the true ones, and when a search
gives another answer while it is timed than when its plan was read. It writes one file to
`eval/runs/`, with the manifest of § 1 and no listing in it, neither id nor title.

**What the numbers will not show.** Whether Brindle is better in general: they are one city, one
snapshot, one machine, about 90,000 listings and one search at a time, and an exact scan gets worse
with size while an index hardly does. Nor whether answers are good: recall is about finding the
nearest listings, not the right ones, and precision rests on ten queries judged by a person and
61 by Claude. And at 95%, about one interval in twenty would look clear by chance alone.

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
query per search; with Brindle's index, one per branch, and one more if every listing was
then checked) and tool calls (one per count). A call the clock cut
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

Comparing retrieval methods calls no model, so it costs nothing. The harness for the runs that do
is not built yet. It will estimate projected spend **before** it starts and refuse to exceed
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
