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
│     parse ──▶ agent ──▶ answer ──▶ end                                │
│                ▲  │     (this loop is inside the agent node)          │
│                │  ▼                                                   │
│                tools:  search_listings   count_matches   field_stats  │
│                        get_listing       get_reviews                  │
│                                                                       │
│   --mode fixed  (the baseline the agent is measured against)          │
│     parse ──▶ retrieve ──▶ check ──┬─ answer ──▶ end                  │
│                  ▲                 │                                  │
│                  └───── relax ─────┘                                  │
└───────────────┬───────────────────────────────────────────────────────┘
                │
     ┌──────────┴──────────┐
     ▼                     ▼
 Anthropic API      PostgreSQL 17
 (parse/agent/       ├── brindle  (the vector type, and an index to choose)
  answer)            └── vector   (pgvector — evaluation baseline)
```

Both graphs end in the same Answer node, so the two modes are compared on what they found
and not on how it was written up. It ranks everything the run found, asks the model once
for up to three recommendations with evidence for each, and checks them (§ 3). A run keeps
the record of how it found them too (§ 7).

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
`unsupported_constraints`. The model can still read the same words differently from one
run to the next. Keeping it to one fixed call is what makes the expensive
schema grounding cacheable, and it means the agent starts from a validated filter
set rather than inventing one.

Four readings of a request are set by rule, so that queries are read as
consistently as possible:

- **A price given with a length of stay is the total for the stay**, and is
  divided by its nights, unless the user says it is nightly. "2 nights under £200"
  is `max_price` 100. Without a length of stay the price is a nightly one.
- **A quality is ranked on, not reported as unsupported.** "Cosy" and "near the
  water" have no column, but the semantic query searches on them. The model labels
  each unsupported ask with its kind, and the code leaves out one labelled a
  quality when the semantic query already says all of it and it does not look like
  a name. A wrong label can still hide a missing amenity, or a place typed in lower
  case or named in one word: it is ranked on, but the user is not told that Scout
  has no filter for it.
- **A flat, an apartment or a house is an entire place**, and a room in one, or a flat
  share, is a private room. The model labels the kind of home in a field of its own,
  `kind_of_home`, and code sets the room type from it where the model set none. It
  never overrides a room type or a property type the model did set, so "a flat or a
  boat" that sets only the boat stays boats only. Another word for a home, such as
  "penthouse", sets nothing unless it is a property type in the data.
- **A purpose is not a request for an amenity.** "With a newborn" does not require
  a crib. A pet is the exception, since a listing that refuses pets cannot be
  booked for one. The model lists what a purpose suggests in a field of its own,
  `implied_amenities`, and nothing in that field becomes a filter. The agent is told
  of them, as `suggested_amenities`, so that it knows a filter exists.

## 2. The agent loop, and what the code refuses to let it do

In `--mode agent`, a single `agent` node runs a tool-use conversation with Claude:
on each turn the model either calls a tool or says it is done, the node executes
the tool, appends the result, and loops. **The model chooses which tool to call
and with what arguments; the code decides what it is allowed to do.**

The loop is written out explicitly. No `create_react_agent`, no prebuilt agent
helper, anywhere in the codebase — the control flow, the stopping conditions, and
the trace are the part of this project worth showing, and a prebuilt agent hides
exactly those. The same reasoning applies to the graph itself: an explicit
`StateGraph` for each mode (`src/scout/graph/build.py`), with named nodes and
visible edges. `scout graph --mermaid --mode agent` or `--mode fixed` prints its
diagram from the compiled graph, and a test fails when the copies below are not
that output. The agent's tool loop is not in its diagram, because it is code inside
one node rather than edges between several. The README has a separate sketch of it.

<!-- Printed by `scout graph --mermaid --mode agent`. Do not edit by hand. -->
```mermaid
graph TD;
	__start__ --> parse;
	agent --> answer;
	parse --> agent;
	answer --> __end__;
```

Fixed mode's loop is made of edges, so its diagram shows it:

<!-- Printed by `scout graph --mermaid --mode fixed`. Do not edit by hand. -->
```mermaid
graph TD;
	__start__ --> parse;
	check -.-> answer;
	check -. &nbsp;relax&nbsp; .-> retrieve;
	parse --> retrieve;
	retrieve --> check;
	answer --> __end__;
```

**A graph that does not end is an error.** LangGraph counts a step for each node a
run visits, and stops at a limit of 10,007 by default. Scout sets its own: exactly
what the mode can need, which is parse, agent and answer, or parse and answer with
retrieve and check between them for each search `SCOUT_MAX_RELAXATIONS` allows. So the limit moves with the
setting, and a loop that runs one step too long raises `RunawayGraphError`. It
never returns what it had, because a run cut short would read as a complete one.
It bounds the graph, not the agent's tool calls, which the limits below do.

### The tools

The tools live in `scout.tools`, and nothing in that package talks to a model.
Each one is a Pydantic input model, a JSON schema generated from it, and a
`run()`. The agent's loop offers `tool_specs(vocabulary)` to the model and runs
whatever it asks for through `call_tool(name, arguments, context)`; the fixed
baseline calls the same function. Results are compact JSON, never prose.

| Tool | Arguments | Returns |
|---|---|---|
| `search_listings` | filters, `semantic_query`, `limit` (default 10, at most 20, and never more than `SCOUT_CANDIDATE_POOL`) | ranked listings: id, name, distance, and the filter-relevant fields |
| `count_matches` | filters | one exact count — how strict a filter set is, *before* spending a search on it |
| `field_stats` | `field`, filters | min, median, max, and how many of the matches publish the field |
| `get_listing` | `listing_id` | the stored fields for one listing, its full amenity list included |
| `get_reviews` | `listing_id`, `limit` (default 3, at most 5) | the newest reviews that say anything, personal names removed, each cut at 500 characters |

**Arguments are flat and complete.** The filter fields sit at the top level
beside the tool's own arguments, exactly as Parse returns them, so the agent
copies a filter set rather than translating it. Every call carries its whole
filter set, and a filter left out is unconstrained: tools are stateless, and a
repeated call is recognisably the same call. Lookups and amenities are names,
never ids. The shape is `NamedFilters` in `scout.retrieval.vocabulary`, which
Parse's own response model extends, and names are resolved by the same
function. There is one difference. Parse records a name the database does not
hold and carries on, while a tool refuses the call, because searching without
the name would quietly widen the search the model asked for. As in Parse, a
tool takes no `near`: Scout has no gazetteer.

There is no `relax` tool. Relaxation is what it looks like when the agent calls
`count_matches` or `search_listings` with different filters — which is the point:
the interesting version of relaxation is a reasoned decision ("only 3 listings
match at £150; the median in Hackney is £180") rather than a blind 15% bump.

**The schemas are generated, never written.** A schema that drifts from its
validator gets the model refused for obeying it. Each comes from the tool's
input model, with each filter's bounds taken from `Filters` (which the
arguments are validated into) and each name field's items enumerated from the
vocabulary, sorted. Titles and docstrings are left out, so renaming a class or
editing a comment cannot move the cached prefix, and each schema carries one
example call. The tests drive the validator with what the schema says: its
example, a value at every declared bound and one just past it, and every name
it lists.

**What comes back.** A search:

```json
{"returned": 3, "limit": 10,
 "listings": [{"id": 412, "name": "Canalside studio", "distance": 0.214,
               "neighbourhood": "Hackney", "room_type": "Entire home/apt",
               "price": 120.0, "accommodates": 2, "rating": 4.85, "reviews": 41}],
 "excludes_unknown": ["max_price"],
 "note": "Every searchable listing was checked: no others match these filters."}
```

Every row carries those nine fields. A field the filter set narrowed on is
added (`bedrooms`, `beds`, `bathrooms`, `minimum_nights`, `location_score`,
`property_type`, `instant_bookable`, `host_is_superhost`), so the model can see
how close to the bound each listing sits. `null` means the source does not
publish the value, never zero. `excludes_unknown` names the filters that dropped every
listing without a value, by the argument names the model writes. It appears only when it is
non-empty. `note` appears only when fewer rows came back than the limit, and says that these
are all that match, because every listing was checked (§ 4).

A search with Brindle's index can say two more things, where every listing was not checked.
`post_filtered` names the filters applied after the ranked scan. The names are the arguments
again, but for `maximum_nights`, which no argument is about. And when its check of a short result was turned off
or had no time, `note` says why more may match, and points at `count_matches`.

The others are `{"count": 57}`;
`{"field": "price", "matches": 57, "non_null": 41, "min": 45.0, "median": 120.0, "max": 400.0}`;
the listing keyed as a search row is, with every stored field; and
`{"stored": 5, "reviews": [{"date": "2026-04-13", "text": "..."}]}`. Counts
and stats carry `excludes_unknown` the same way. A refused call is
`{"error": {"code": "unknown_name", "fields": ["neighbourhoods"], "message": "..."}}`.

**A refusal is a result; a failure raises.** A model mistake comes back as a
`ToolError` from a closed set of codes, so the evaluation counts invalid calls
by kind rather than grepping prose:

| Code | When |
|---|---|
| `invalid_argument` | the arguments do not fit the schema, or break a bound a filter enforces. An empty price window names both `min_price` and `max_price` |
| `unknown_name` | a neighbourhood, room type, property type or amenity the database does not hold. The message suggests the closest real names |
| `unknown_field` | a `field_stats` field off its allowlist |
| `guest_floor` | a filter set that fits fewer guests than the request asked for |
| `not_found` | a listing id that does not exist |
| `unknown_tool` | a tool name that is not offered |

`fields` names every argument at fault, and only names the tool defines: a key
the model invented is recorded as `<unexpected argument>`, and a tool it
invented as `<unknown tool>`, because the text itself is the model's own and
could be anything, a listing's title included. `message` is written for the
model and can quote what it sent, so a record of the call keeps the code and the
fields and leaves the message out, and keeps no arguments at all for a refused
call (`ToolOutcome.arguments` is `None`). A call that ran records its arguments
in canonical form, as they ran, so two calls that mean the same thing are
recorded the same way. The message spells out at most ten mistakes and cuts long
text, so a refusal stays small, while `fields` still names every argument.

Validation is stricter than Pydantic's default in three places, each of which
would otherwise run a different call from the one meant or break the run:
`true` is not the number 1, infinity is not a bound (it is not JSON either), and
search text the encoder could not read is the model's mistake, not a system
failure. A database failure is not a refusal. It
raises `RetrievalError`, with the server's error as its cause, and is never
returned as an empty result: the agent cannot tell "no listings matched" from
"the database is down", and would start loosening filters to fix a broken
connection.

**The guest-count floor is enforced here**, not in the loop, so every call
through a tool meets it, whichever mode made it. A filter set whose
`min_accommodates` is below the group size Parse read from the request, or
leaves it out, is refused. Raising it is fine.

**So is the length of the stay.** A guest gives one number, which reaches the filters as
`max_minimum_nights`: how many nights a host may insist on. The same number is held against
the longest stay a listing takes, as `Filters.stay_nights`, which no schema offers and nobody
writes. `resolve_names` sets it, once for every caller. In a run it is the request's own
number, so a call that raises `max_minimum_nights` or leaves it out can find a place that
insists on a longer stay, and never one that does not take the stay. When the request gave
no length of stay and a call does, the call's is held. A listing that states no longest stay is
never left out for it.

**`count_matches` counts what a search would rank.** Its predicate is
`where_clause`, composed by the same code as the search's, so a `float4` bound
rounds the same way and an amenity reaches the same column. It leaves out any
listing without an embedding, because no search returns one. Both read every listing,
so the two agree. A test runs the statements a search with Brindle's index sends, every
fan-out branch, as exact scans with no limit, and compares the ids they match
with the count.

**`field_stats`** maps the field the model names through an allowlist
(`price`, `accommodates`, `bedrooms`, `beds`, `bathrooms`, `minimum_nights`,
`rating`, `location_score`, `reviews`) to a `psycopg.sql.Identifier`. A field
off the list is refused before any SQL is composed, and the composition refuses
it again. The median is `percentile_cont(0.5)`. Like the minimum and the
maximum it ignores listings that do not publish the field, and `non_null` says
how many values it was taken over.

**`get_listing` leaves the description out**, along with Airbnb's id and the
coordinates. Descriptions are host-written and some carry the host's first
name, and the decision is not to show them (`docs/DATA.md` § 4). **`get_reviews`**
passes every review through `review_display_text`, the one path review text
takes to the embedding and to a reader, so names are removed exactly as they
were before embedding.

Every database read a tool makes beside a search runs on the search's pool, in
a read-only transaction with the same statement timeout.

### The limits

Every one of these is enforced in code, has a test proving it fires, and has a
test proving that the run still ends properly when it does. The decisions are
pure functions in `src/scout/graph/limits.py`, asked before every model turn and
before every tool call:

| Limit | Default | Why |
|---|---|---|
| Tool calls per query | 10 | The loop must terminate on a budget, not on the model's goodwill |
| `search_listings` calls per query | 4 | Searches are the expensive call — embedding plus a ranked scan |
| Guest count | — | A filter set that lowers `min_accommodates` below the parsed value is **rejected** with a structured error. A place that cannot fit the group is useless however well it scores |
| Repeated calls | — | An identical call with identical arguments is not executed twice: the cached result is returned and the repeat is noted in the trace |
| Cost | $0.10/query | Priced from real token counts as the loop runs, not estimated |
| Wall clock | 60 s, the last 20 of them kept for the answer | Counted from before Parse. Parsing and searching stop at 40 s, so that a search that ran out of time can still end in an answer |

How each is counted:

- **Calls, not turns.** One model turn may ask for several tools at once, which
  saves round trips the clock is made of. Each one counts. They run in the order
  asked, and the first that would pass a limit ends the run. A refused call and a
  repeated one count too, so no mistake is free to make for ever. The loop is a
  `for` over one more turn than there are calls, so a model that has used its
  last call still gets to read the result and close.
- **Searches that ran.** A refused search never reached the database and a
  repeated one was answered from the first, so neither uses up a search, and
  either is still answered when no searches are left.
- **Repeats** are recognised by the tool's name and its canonical arguments, so
  list order, a duplicate name or a filter written out as `null` does not make a
  call different. A refused call is remembered as well.
- **Cost** is the whole query's, Parse included. The loop checks it before each
  model turn and each tool call, so the agent's priced spend can pass the ceiling
  by the one turn that crossed it. The answer's call is not made at all once the ceiling
  is reached. Two things fall outside that check. Parse's
  second attempt, after a rejected answer, is priced but not checked first. And a
  try that timed out may have been billed, but no answer came back to price, so
  the reported cost is then a floor. A model with no published rate is refused
  before the agent's first call.
- **The clock** is checked between steps, and a check cannot interrupt a step. So
  the time that is left is also set as a limit on every model call, Parse's
  included, and on every database transaction, whose `statement_timeout` is set
  again before each branch of a search.
  - **One try of a model call gets at most 30 seconds**, the client's own ceiling,
    so that a hung socket cannot use up the query. It is fixed: raising
    `SCOUT_QUERY_TIMEOUT_S` does not raise it. An answer that takes longer is cut
    off, tried again if there is time, and cut off again, and the run can end as
    `timeout` with neither try priced. A turn that used all 8,192 tokens it is
    allowed might not fit. Only when what is left past the ceiling is too little
    for another try does a try get that as well.
  - **A failed try is made again** only if at least 5 seconds would be left after
    the wait. Otherwise the API's error is raised at once. The SDK's own retries
    are off for these calls, because they sleep for as long as the server asks.
- **The answer has a clock of its own**, because the search's is the one that has run
  out after a timeout. It has `SCOUT_ANSWER_TIMEOUT_S` from when it starts, or what is
  left of the query if that is less. Ranking what was found and reading its reviews
  share 3 seconds, and get them however late the search ended, so that what it found is
  not lost. The model call gets the rest, less half a second to check the
  reply in, and with under 5 seconds for it the call is not made. Settings that would
  give the answer the whole query, or under the 8.5 seconds its parts can need, are refused
  at startup. **These numbers are guesses.**
  They come from the first twelve real runs, whose searches took 5 to 18 seconds, and from
  nine answers of the kind written now, which took 7 to 11. The evaluation has to reset them
  from the slowest it sees.

What the clock does not bound:

- **A database connection that goes silent.** This is a known gap with no upper
  limit. `statement_timeout` is enforced by the server, so if the server or the
  network stops answering, nothing on Scout's side gives up, and the run waits
  for as long as the operating system keeps the connection open.
- Embedding the query text, which is not interrupted. A second statement in one
  read, which shares the first one's limit. A model answer that arrives in
  pieces, because the socket timeout restarts with each one. Each of these can
  end a run late.

A run ends with one stop reason: `finished`, `tool_budget`, `search_budget`,
`cost_ceiling`, `timeout`, or `error`. The last is a model turn that could not be
used, because the model refused, said nothing, or was cut short. All six end the
run normally, with the listings found so far. A failure of the API or the
database raises instead, with one exception in each. A model call that timed out,
or a statement the server cancelled, with two seconds or less of the time to search
left ends the run as `timeout`. That is nearly always Scout's own limit, but it
cannot be told apart from an API that hung or an operator's cancel at the same
moment. The two seconds allow for Postgres timing statements on the wall clock,
which can jump. Earlier than that, both raise. So does a Parse that runs out of
time, since there is nothing yet to hand on.

**An answer to a search that was cut short must not read like a complete one.** That is the
worst output this system can produce, so code says it before the first listing: "I ran out of
time, so there may be better ones" (§ 3). A test holds that to every stop reason, combined with
everything else a run can have to say. Which filters were loosened is in the trace, and on the
state as `unmet_filters`: each of the request's filters that some search behind the candidates
loosened or dropped, worked out by code from the searches themselves, and every filter asked
for when nothing was found. The answer says instead what taking each listing would give up.

When it finishes, the model says in a few sentences why it searched as it did and
what the numbers showed. That text goes on the state as `explanation`, for the trace.
An agent run that a limit ended has none.

**What the run changed is said by code, never taken from the model's account.** On its
first real run the agent searched without the rating, then wrote that it had not
loosened it. So the trace's `Searched` line lists what each search changed and found,
from the attempts. Every search result the model reads also carries
`loosened_from_request`, the request's filters that search did not hold to, worked out
by the function behind `unmet_filters`. That is meant to make the model's own words
likelier to be right. Nothing enforces it, so nothing may rely on them. With a length of stay,
the result of a search, a count or a statistic says as `left_out` which places are not in it
for that. The tools call a filter that is left out unconstrained, and this one never is. The
real model has not been tried with it.

### Why `--mode fixed` exists

`--mode fixed` is the hardcoded path: search, and if fewer than
`thin_result_threshold` rows come back, loosen one filter by **rule** and search
again, at most `max_relaxations` times. Its searches and counts go through the
same tools as the agent's, with the same 20-row cap on a search, the same
guest-count floor, the same clock and the same record of each call. Besides who
decides, the budgets differ: the agent stops at 10 tool calls, at 4 searches and
at the cost ceiling, and this path is exempt from all three. Its counts alone have
a median of 10 on a thin request. `max_relaxations` is what bounds it, and the
default of 3 allows the same 4 searches.

It is not dead code, and it is not a fallback. It is the comparison that makes the
evaluation mean something: does letting the model choose tools actually beat a
hardcoded path, on result rate, precision, latency, and dollars? If it does not,
that is a real finding and the README says so. `--no-relax` narrows it further to
a single search, for the "does the loop help at all" control.

The path is in `src/scout/graph/fixed.py`, with its rules in `relaxation.py`.

**What it may loosen.** Every filter but three, so that no filter the agent can
loosen is out of its reach. `min_accommodates` is never loosened: no rule can name
it, and the tools would refuse it. Nor is the length of the stay: raising `max_minimum_nights`
lets in places that insist on a longer one, and not places that do not take it (above). `near`
is left out because no tool takes one and Parse never sets one, so there is no radius to widen.

| Move | Filters | Step |
|---|---|---|
| Raise a ceiling | `max_price` | +15% |
| | `max_minimum_nights` | +1 night |
| Lower a floor | `min_price` | −15% |
| | `min_rating`, `min_location_score` | −0.2 |
| | `min_bedrooms`, `min_beds` | −1 |
| | `min_bathrooms` | −0.5 |
| | `min_reviews` | halved |
| Drop one of several | `amenities` | one amenity |
| Give up a filter | `neighbourhoods`, `room_types`, `property_types`, `instant_bookable`, `host_is_superhost` | all of it |

A floor that reaches zero is cleared, because a floor of zero still excludes
every listing that does not publish the value.

**How it chooses.** It counts what each permitted move would match, with one
`count_matches` per move, and takes the one that opens up the most listings. The
constraint loosened last time is never loosened again straight away, and each
amenity is a constraint of its own. Four moves are last resorts: giving up the
area, the room type or the property type, and lengthening the stay. They change
what was asked for rather than how strictly, and are taken only when no other
permitted move would add a listing. If no move adds one, two filters may be
blocking together, so it loosens the first in a fixed order and tries again.

That exception is a trade, not a free improvement. On 150 made-up requests that
matched fewer than five London listings each, taking the biggest count every time
gave up the neighbourhood first for 90 of them. With the exception that fell to
36. Judged by counts alone, 135 of the 150 then reached five matches, against
141 without it. The step sizes matter much less: price steps of 10% to 30% and
rating steps of 0.1 to 0.3 gave between 132 and 137. One 15% price step typically
matches 1.27 times as many listings, and one 0.2 rating step 1.23 times. These
are read-only counts from one check on 2026-12-24, not the evaluation.

Not loosening a constraint twice running has a cost too. A request with one filter
to loosen gets one step and then ends, relaxations unused. And the area can go
while a second price step would still have helped, which happened to 3 of the 150.
Allowing repeats changed the result little: 134 of the 150 reached five.

**How it ends.** It records `finished` when the latest search returned enough, or
when the rules leave nothing to loosen, and `search_budget` when there was
something to loosen but `max_relaxations` did not allow it. So `finished` does not
mean enough was found.

It runs on the agent's clock, by the same functions in `limits.py`. That clock
starts before Parse, is asked before every search and every count, and is set as
the limit on each database statement. A run records `timeout` when it needs another
search or count and no time is left, or when a statement is cancelled with two
seconds or less to go. A last search that ends late but returned enough is still
`finished`. Any other database failure raises, and is never read as a thin result. A
relaxation chosen just before time ran out is recorded, but no search used it, so
`attempts` is the authority on what was searched. The trace says that such a one was
never used, and `--json` marks it `"searched": false`.

However it ends, it leaves what an agent run leaves: every listing found,
`unmet_filters`, and an `explanation`, which here is written by code from the
searches that ran, and is there whichever way the run stopped.

**What it costs.** No tokens after Parse, but before each relaxation a count for
every move it could make, and one more for the request as asked before the first.
In the same check a request needed a median of 10 counts and at most 25, at about
45 ms each. The evaluation has to report that next to the agent's tokens.

**What it cannot do.** The agent can move a bound by any amount, remove it, or
change several filters at once. This path moves one filter one step. It is not
offered "remove the price ceiling", because removing a bound always matches at
least as many listings as moving it, so a rule that takes the biggest count would
never do anything else.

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
loudly. The parse schema requires every field, with an unset filter written as
`null` and an unset list as `[]`: the API compiles the schema, and refused it
("Schema is too complex") while the sixteen filters were optional. Validation
still reads a missing filter as unconstrained. An invalid tool call is returned to the model as a structured error and
counts against the tool budget.

Model IDs come from settings (`model_parse`, `model_agent`, `model_answer`), never
from a node.

**The answer returns evidence with each reason, and code looks it up.** For each
listing it recommends the model returns up to four passages, each the id of a document it
was sent and words copied from it, then a reason written from them. Code finds the words
in that document as one unbroken run, allowing only for what a careful copy may change:
capitals, spacing, curly or straight quotation marks, kinds of dash, and punctuation at
either end. A review passage must have at least 12 characters, so that "great" is
evidence of nothing. What is printed is the document's own words, out to the ends of the
sentence, so that "quiet at all" cannot be lifted from "not quiet at all". No sentence ends
before a small letter, because the rest of "NOT (!) quiet" is still to come. A stored fact has
to be copied whole, for the same reason. A passage that fails is thrown away and counted,
and a reason with none left goes with it.

The API has a citations feature that does the looking up itself, and it was tried first.
In five real answers, four of twelve reasons came back citing nothing, and three had the
cited sentences pasted onto the end. It also cannot be combined with a response schema.
With one, evidence is a field the model has to fill. In 27 real answers since then every
passage was found, and in nine more with the model's thinking turned off, all but two were. **What neither can show is that the evidence supports the
reason.** At least five of the 24 reasons in the first ten whole runs said something false, with
real evidence under every one. It is printed so that the reader can judge.

**What went wrong in those five is now ruled out where code can do it.** Four told the guest
that they had asked for a whole place. They had not: a note to the model said that the first
pick had to be one. The note now says only which listings are main picks and which are
backups, and not what a backup gives up. Three
of the four also said that nothing mentions a kitchen, which all three listings list. No
filter has kitchens, so nothing had told the model. The common amenities a listing lists are
now among its facts, by names from a fixed list, because an amenity can be any text a host
typed. One gets a name only when every other word in it is a known make, size or kind, so a
wine refrigerator is not told as a refrigerator, nor a broken oven as an oven. That names 99.3%
of what London listings give, and everything a filter can match there. For the rest nothing is said, so
the model is told to write that nothing mentions a thing, not that it is not there. What was
asked for is told as what is there: a filter finds a yoga mat for "gym", and the guest is told
of exercise equipment. With the longer
instructions, that took the prompt from about 5,000 tokens to about 8,000. The last counted one guest as
two, so a reason in which "another guest" or several are said to have written something, with too
few reviews behind it, is dropped. A count worded some other way gets through.

Asked for the same ten answers again, the model gave 27 reasons, and 2 said something false.
That shows the fixes work on the requests they were made for. **On five new requests, 2 of 15
did**: a guest's slip in the middle of praise was passed on as a drawback, and a quiet
neighbourhood became a quiet home, both over real quotations. Others left out something that
mattered, or gave one side of a review. Code cannot see any of that ([all three rounds side by
side](STATUS.md#what-the-answers-have-been-like)).

**A contact is looked for by two simple rules that take too much.** A dot with small letters
straight after it is an address, and seven digits in a row are a phone number. They replaced a
list of endings and a pattern for dates, which grew with every review and still let some
through. A missing space or a date can now cost a listing its quotation. The naming of amenities, these
rules and the end of a sentence were all changed after the last real run, and have not met the
real model.

**The model thinks before it writes, at `low` effort**, and may use 3,000 tokens for both.
Turned off on the same ten, it answered in 2 to 4 seconds in place of 7 to 11 and for half
the money. But two passages were not in the reviews, one reason was dropped for miscounting
guests, one recommendation did not come, and one reason offered a room in somebody's home as
the guest's own kitchen. With thinking on, none of that happened, though 2 of its 27 reasons
said something false.

**Everything is in English**, whatever the request is in. The prompt says so. Reviews are
quoted in the language they were written in, and are not translated.

The schema is the same for every query, because one that listed a query's own documents
would be compiled afresh and would cost the cached prefix. It has a place for a first, a
second and a third recommendation rather than a list. As a list, four of five trial answers
stopped after one. With places, the model has to write `null` to offer fewer than three,
and cannot offer more. The API takes no upper limit on a list and does not enforce the
length of a string, so the most passages and the shortest one are held to in code. Whether
a listing has each amenity the request asked for or hinted at is printed by code as well,
because a reason can forget to say.

**Code decides what may be offered, and as what** (`scout.graph.offers`). The model chooses
among the listings it is sent and writes the reasons.

- **A main pick** meets every filter. Having a place to yourself counts as one more, by the
  project owner's decision: when the guest named no kind of place and a whole one meets every
  filter, a room is not a main pick. When no whole one does, rooms that do are main picks.
- **A backup** gives one thing up, and comes after the main picks under a heading that says what:
  "If you could go £12 over your £90 a night:", "If you could do without a lift:". Code works it
  out from the filter the database says the listing breaks and the value the listing states. When
  the host's own words mention an amenity the filter did not find, such as "Tumble dryer", what is
  given up is being sure of it. A longer minimum stay than was asked for says what it costs over
  the budget, and the price under it is for that stay.
- **Main picks and backups are three together at most.** When the model passes over every main
  pick, the best ranked is put first. When it picks only rooms for a guest who named no kind of
  place, and a whole one is on offer, that has the last place. For such a guest three of the eight
  listings sent are whole places, when that many are on offer.
- **When nothing meets every filter** there is no main pick, and the listings that give up the
  fewest things are offered, with all of them in the heading. The opening says that nothing does
  only when every place that fits would have been seen.
- **Never offered:** a listing too small for the group, or that does not take a stay that long.
  Nor, while there is another, one that at least three guests rated under 3.5 on average. The same
  goes for a place more than a quarter over the budget a night: a little over is a trade, and £640
  for a guest who has £60 is not.

The model is asked to give the last place to a backup when it has something the guest needs that
the main picks lack. It is told which listings are backups and not what they give up, because that
can be a price, and because a note about the first pick was once passed on as the guest's own wish.
It has met the real model on three requests (`docs/STATUS.md`).

**At most three sentences come before the first listing.** Code writes each from the record, and
only when it could change what the guest books:

1. How the budget was read. If the price was in another currency, that it was read as pounds.
2. What makes this less than a complete answer, in one sentence: that nothing here is sure to meet
   the whole request, that there is no whole place, that a limit ended the search, or that the
   reviews could not be weighed. With fewer than three main picks, also "I may not have seen every
   place that fits", unless some search checked every listing and returned all that match the
   request or something looser. Only after such a search does it say that nothing is sure to meet
   the whole request. A count does not end the doubt, even one of zero. "Sure", because a listing
   that does not state a value breaks a filter on it.
3. The asks nothing here can settle, in the guest's own words: "I can't check “free in June”". An
   amenity with no filter, and an ask of no sort Parse has a label for, are left to the reasons,
   which are asked to say what the reviews and facts show of each thing the guest needs. They are
   said here only when no reason was kept. A kind of place no filter has, such as a castle, is
   said whenever Parse reports it: Parse says when the home is called by such a word, though not which ask that is, so
   then every ask it had no label for is said. The labels are Parse's, and can be wrong.
4. That places with no rating were left out, with fewer than three main picks and if there is room.

One more search for rooms, when the guest asked for a whole place, was considered and left out. It
would add a search to every such query to offer something the guest ruled out by asking.

**Once the search has ended, there is always an answer, unless the database fails.** What
the model does not write, code does:

| What happened | What the answer is |
|---|---|
| Nothing was found | That none meets the request, if every listing was checked, or else that the search found nothing, and the budget searched. No call is made |
| The reply was cut short after at least one whole recommendation whose reason can be kept | What it had finished, held to the same checks, and that there may be better ones |
| The model timed out, refused, had finished nothing or replied in another shape, or the API failed | The best three by rank, main picks first, with what code prints of each and no reasons. The answer says that the reviews were not weighed, and the trace says why |
| The query had reached its cost ceiling, or under 5 seconds were left | The same, and no call is made |
| A reason could not be kept | Its listing is still recommended, without it |
| Ranking or the reviews could not be read, or took over 3 seconds | An error. An order nobody measured would look like any other |

Each listing's price, which of the amenities asked for it lists and what it gives up are always
written by code from what is stored. A reason that names a price is dropped. A guest's quoted words
can name one.

Every model setting defaults to Claude Haiku 5.5, which thinks before it answers unless
told not to. Both kinds of thinking block the API returns, `thinking` and
the safety-redacted `redacted_thinking`, are kept verbatim, and nothing reads an
answer from them: the text and the decoded body come from text blocks alone. How
much a model thinks is set by an optional effort level on the request, sent as
`output_config.effort` beside the response format. With no level set no field is
sent, because a model without effort levels rejects it. The boundary keeps the
list of models that take one, and both backends refuse a level for any other
before the call. Parse asks for `low` on every request to a model that takes
a level, a constant rather than a setting: its output budget is sized for that
level, and the API renders the level into the prompt, so one that moved could
cost the cache. Its retry quotes the rejected answer in a new user turn rather
than replaying it as an assistant turn, so the retry never carries a thinking
block or an answer stripped of the thinking that produced it.

The agent asks for `medium`, a constant for the same reasons. It has to reason
about which filter to loosen, and `low` is the level at which the model is
documented as likelier to skip a search or stop early. Its conversation only
grows, and each of the model's turns goes back as written, because a thinking
block is valid only in the exact conversation that produced it. Two things are
changed, since either would fail the next request: a blank text block is left
out, and half of a surrogate pair becomes U+FFFD. A request can also carry a time
limit, which bounds the call and is no part of what the model is sent.

## 4. Retrieval

### A search reads every listing that matches

`Retriever.search` in `scout.retrieval.search` embeds the semantic query and sends one statement:
every filter as one `WHERE`, ordered by distance, with a limit. PostgreSQL tests every listing, works out
the distance of each one that passes, and keeps the closest. **No index is used, so nothing is missed.** A
search that fills its limit holds the true closest. One that comes back short, or empty, holds every
listing that matches, and says so to the agent and in the trace.

Until 31 December 2026 a search went through Brindle's index, and read every listing only when that came
back short. Then the two were [measured on 71 London searches](RETRIEVAL_RESULTS.md). Reading every listing
found all of the true ten. The other way found 92.1%. It took 38 ms at the median and 169 at p95, beside the
20 seconds or so a query spends waiting for a model. With many more listings, or many searches at once,
that could change, and neither was measured. So the index is still there, [as a choice](#searching-with-brindles-index).

- **No index can answer it unseen.** A search switches index scans off for its transaction. Postgres treats
  those switches as a cost and not a ban, so the search also reads the plan before running it, and raises if an
  index is in it. An ordinary index on a filter column is kept out in the same way. Scout has none: they would
  help the median and not the slowest searches ([the figures](RETRIEVAL_RESULTS.md#against-the-others)).
  Tests compare every kind of filter with a search worked out in Python, with both vector indexes there and with
  neither, on connections set up to favour an index.
- **It needs every listing embedded,** because one without an embedding has no distance and is in no search
  and no count. So a process refuses to start on a database where some have none, and says to run
  `scout data embed`. After an interrupted run it would otherwise search half a city and say that no others match. A reload under
  a running process can still leave some waiting, which is why the trace says "every searchable listing".
- **It has the time the query has left.** `statement_timeout` is set to that as the search starts and again once
  the plan has been read, and
  waiting for a connection is bounded the same way. One that runs out is cancelled and raises, and the run ends
  as `timeout`, never as "nothing matched". The server enforces it, so it does not bound a connection that has
  gone silent (§ 2).
- **Settings last as long as the search.** They are made with `set_config(..., true)`, inside its
  transaction. A pooled connection keeps session state, so a `SET` would leak into the next search.
- **One long-lived pool, grown only under real concurrency.** It opens with one
  connection and grows towards `SCOUT_DB_POOL_SIZE` only while searches overlap. Each
  checkout is checked with a round trip, so a connection the server dropped is replaced
  instead of failing a search.
- **An older Brindle than 0.5.0 is refused,** whichever way Scout searches, by `scout doctor`, `scout data
  index` and every command that searches. The embeddings are stored in Brindle's vector type, and one version is
  tested.
- **Ties are broken on the listing id,** so the same search always comes back in the same order.
- **A failure raises, never returns empty.**

A search returns `Candidate`s (the fields ranking and an answer need, lookups resolved to names) and one
`Attempt`, its record: the filters, the row count and time of each statement, whether every listing was
checked (`exact`), which filters left out listings that do not state a value, and the embedding and total time.

Both modes reach it through the `search_listings` tool, so it lives in the retrieval layer, which the tools
may depend on, rather than in the graph, which they may not. `Retriever.search_exact` is the same search whatever the
method is set to. `scout eval label` shows a person its results, and the comparison counts the others against them.

### Searching with Brindle's index

`SCOUT_SEARCH_METHOD=brindle_index`, after `scout data index` has built it. Trying this idea on real
listings is why Scout exists. Given `WHERE price < 200 AND accommodates >= 2 ORDER BY embedding
<=> $1 LIMIT 10`, there are three ways to run it:

1. **Post-filter** — vector search first, filter the results. Cheap, but if only
   2% of listings match the predicate, the top-100 nearest may contain almost no
   matches. Recall collapses.
2. **Pre-filter** — filter first, then compare every match. Correct, and slower the more
   listings there are. This is what a search does by default.
3. **Pushdown** — evaluate the predicate *during* graph traversal, so the search
   budget is spent on nodes that can actually be returned. This is Brindle.

`scout eval retrieval` measures all three ([the result](RETRIEVAL_RESULTS.md)). The rest of this part is
about the third, and none of it applies to a search as it runs by default.

#### The constraints Brindle imposes

Verified against Brindle 0.5.0, the version in the image. These are not guesses — they shape
the schema.

| Constraint | Consequence for Scout |
|---|---|
| Numbers, booleans, dates and text can be filter columns, and text only by equality | Neighbourhood, room type, and property type are **integer foreign keys**, chosen when Brindle took numbers alone. They still suit it: an id is compared as it is, where text is compared by a hash and then again on the row |
| Filter columns must be **key columns after the vector**, never `INCLUDE` | `EXPLAIN` must show `Index Cond`, not `Filter`. An integration test asserts this |
| `=`, `<`, `<=`, `>`, `>=`, `BETWEEN` and `= ANY`, joined by `AND`, are pushed down | `OR` and `NOT` are not. "Either of two areas" is a list, so it is |
| PostgreSQL allows ≤ 32 key columns per index | The vector plus every filter column must fit in 32. The amenity boolean budget is what is left over |
| A ranked scan returns at most `brindle.ef_search` rows | Postgres knows it. Where it expects a scan to come back short, or thinks it dearer, it reads the whole table instead, which is exact. So **the record of every search says which it was** |
| A NULL vector is skipped by ranked scans, and not by a plan that reads the table | Every search asks for listings with an embedding, and the index build refuses a listing without one |
| Adding rows to an indexed table is far slower than indexing them afterwards | Load all rows, *then* build the index |

#### Disjunctions

`filters.neighbourhoods = ["Hackney", "Islington"]` becomes two retrievals merged by distance and
deduplicated by listing id. Fan-out is capped (default 4). Past the cap, one statement carries the
whole list, as `= ANY`, and the index tests it as it walks.

Brindle has taken lists since 0.4.0, so one statement would do below the cap as well. The fan-out
is from before that. Both runs of the comparison sent a statement for each area, by rules written before
the first ([EVALUATION.md](EVALUATION.md#retrieval)).

#### The one filter that is not in the index

The longest stay a listing takes (`maximum_nights`) is tested after the ranked scan. As a key
column it would be the 31st of 32. It could not be pushed down as it stands in any case: a listing
that states no longest stay is kept, and "at least this, or not stated" is an `OR`. So a search
with a length of stay always has `maximum_nights` among its `post_filter_columns`.

When a search fills its limit, the trace does not mark that as a weakness, as it does any
other condition tested after the scan, because it costs little. Most listings take the stays guests
ask for, and the scan has up to 100 to give for the at most 20 a search returns. If Postgres expects
too few of them to be left, it reads every listing instead. Otherwise, a search that comes back
short checks every listing, as below, and if it could not, the trace names the condition.

**It does cost something, and the trace does not say so.** How much depends on the listings. On
92,633 made-up ones, 60 searches for the closest 20 inside one neighbourhood found 0.7 points fewer of
them with a stay of 90 nights than with none, on Brindle 0.0.1. On a harder made-up set they found 4 to
5 points fewer, on that version and on 0.5.0 alike. The longer the stay, the more it costs, because
fewer listings take it: two London listings in three do not take one of over a year. Over the whole
city almost nothing was lost, and no search came back short.

#### How it runs

`Retriever._search_index` composes the branches above, runs them, merges and records.

- **Postgres chooses how to answer, and the record says how.** It counts, for each connection, how often
  the table was read from end to end and how often an index was searched. Scout reads both counts
  around every statement. So the attempt says of every branch whether Brindle's index answered it
  (`from_index`), and whether the whole search is `exact`. It goes by what ran: a plan read beside the
  statement could differ from the one that ran, if new statistics arrived in between.
- **Only a table that was seen to be read makes an answer complete.** Neither count moves when the server
  has `track_counts` off, when a parallel worker ran the whole statement (`debug_parallel_query`), or when some
  other index served it, such as one you added on a filter. Then `from_index` is not known. Nothing is
  claimed for the index, and a short result is checked. So the cost of not knowing is a second scan, never
  a wrong "no others match".
- **`brindle.ef_search` is set for each search,** with the time limit, and the limit is set again before
  each branch.
- **Branches run sequentially**, on one connection, in one transaction.
  Running them concurrently would need a connection per branch, to save a few
  milliseconds.
- **The merge is deterministic.** Sorted by distance with ties broken on listing
  id, each listing kept once at its smallest distance, truncated to the limit.
- **A database error in any branch** raises and discards the branches that succeeded.
- **A table the index is not on is refused,** at startup
  and again at the start of every attempt, since a build that replaces the index can drop it under
  a running process. The attempt takes its lock on `listings` *before* that
  check, so a `DROP INDEX` cannot land between the check and the first branch.

**A short result is still every listing that matches.** The index cannot promise that by
itself. Its walk through the graph has a fixed budget, set by `ef_search`, and when a
handful of listings match, it often ends before it has reached them. On London, with
Brindle 0.0.1, a filter that 8 listings match found 4 of them on average. On its first real
run the agent was told that nothing matched, and repeated it to the guest, when one listing
did. Brindle 0.5.0 still misses some: on ten London searches that fewer
than ten listings match, it found 71% of them.

So when fewer than the limit came back, the search reads every listing as well, by the statement a search
is by default. When Postgres was seen to have read every
listing already, there is nothing left to check. A search whose index fills the limit never pays for
the check. It is still approximate: it may not hold the very closest.

If the query's own time runs out during the check, the search hands on what the index found and
says that it may not be all. And if a listing the index found is gone by the time every
listing is checked, the data has changed in between, and the search raises.

**Nothing exact is counted as the index's work.** The attempt keeps what the index found
by itself in `index_rows`, which is empty when it was not used, and says in `exact` whether every
listing was checked, by Postgres's own choice or afterwards.
`SCOUT_EXACT_WHEN_SHORT=false` turns the check off. To measure the index, Postgres has to be steered to
it as well, as `scout eval retrieval` does, or it may read every listing by its own choice.

### Ranking what a run found

A search orders by distance. An answer needs more than that, because a run can
search several times, in different words and with different filters. Between the
last search and the prose, `rank_candidates` in `scout.graph.evidence` puts every
listing found into one order, and `fetch_evidence` reads the reviews of the few an
answer will consider. Neither involves a model, so the order can be evaluated on
its own. The Answer node calls both.

**Every listing is measured against the request.** A distance only compares with
another to the same text, and the agent words each search itself. So
`Retriever.measure` reads the distance from every listing found to Parse's semantic
query, and which of Parse's own filters the listing breaks, in one lookup by
primary key. It is not a ranked scan, so it is exact and `ef_search` does not cap
it. Each filter is tested by `where_clause`, the predicate `count_matches` uses, and a
test compares them with the search's own statements over every row. A listing that
has vanished since it was found raises.

The order, in `scout.retrieval.ranking`:

1. **Listings that meet the request, then those that do not.** After a filter is
   loosened, the closest listings can all break it. On London, a search for four
   guests under £60 followed by one with no ceiling gathered 200 listings, 100 of
   them under £60, and the five closest were all over it or had no price. Each
   listing carries what it breaks, so an answer can say what taking it gives up. It covers
   only what Parse could express as a filter; the rest of the request is in
   `unsupported_constraints`.
2. **Closer first, where the difference means something.** Listings within 0.02 of
   the closest of them are tied. Exact ties are rare (50 embeddings are shared
   among 92,633 listings), and five requests, each worded two other ways, moved
   listings relative to each other by a standard deviation of 0.019 to 0.076, so a
   smaller gap reflects the phrasing.
3. **Within a tie, the better rating, weighed by its reviews.** Three in four
   listings with a single review are rated 5.0, so the raw rating would favour the
   least evidence. A rating is averaged with 30 reviews at 4.74 before it is
   compared. The mean is fitted to the snapshot. The weight is a judgement: a fit
   weighted by review count gave 28 to 42 reviews, and an unweighted one 36 to 154.
   An unrated listing counts as average: unknown is not zero. What is left falls
   to the review count, the distance, then the id.

Both constants belong to this embedding model and this snapshot. They come from
probes of the index, not from relevance labels, and the evaluation has yet to say
whether the order helps.

`fetch_evidence` takes at most three reviews per listing through the same path as
`get_reviews`, so names are removed the same way. Its result is the closed set an
answer may cite. In one recorded run, ranking 100 London listings took 15 ms, most
of it embedding the request again, and reading the reviews of five took 11 ms (the
encoder held to one thread on a busy machine).

## 5. Schema

`listings` holds one row per searchable unit. Its filterable columns are typed so that
Brindle's index can hold them; its text columns are for display and for building `doc_text`.

Nullability is load-bearing: **a NULL satisfies no comparison**, so `rating >= 4.5`
silently excludes every listing with no rating. The run's record says so for each search
such a filter was part of.

Column width is load-bearing too. `price_gbp`, `bathrooms`, `rating` and
`location_score` are `float4`, and a Python float binds as `float8`: compared
with one, the column is widened first, so a rating stored as 4.7 becomes
4.69999981 and fails `rating >= 4.7`. On London that dropped all 577 listings
rated exactly 4.70 from "4.7 or above". The filter mapping rounds a bound on a
`float4` column to single precision before binding it, as the stored values
were, and a test ties that column set to the table. Rounding in Python rather
than casting with `::real` matters: the cast raises outside single precision's
range, where the rounding saturates (a ceiling of 1e39 becomes infinity).

Full column list: `migrations/0001_initial.sql`, which is the authority on the
column types, on which columns are nullable and why, and on how much of the
32-key-column index budget is left for amenity booleans. `0002` amends it with
what the snapshot turned out to contain: `price_usd` became `price_gbp`, because
London's prices are quoted in pounds, and `instant_bookable` became nullable,
because the scrape no longer publishes it.

`0003` spends 13 of the 15 amenity slots on `has_*` booleans, for Brindle's index, and records
the reasoning: the criterion is selectivity against demand, because a predicate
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

`0005` adds `maximum_nights`, the longest stay a listing takes. It is the one nullable
column a filter reads without leaving out the listings that do not state it, because the
condition is `(maximum_nights < nights) IS NOT TRUE`. So a database that is migrated and not
loaded again answers as it did before. A value the load cannot read, one below 1 and one too
large for the column are stored as unknown, and the load says how many.

**Where the listings are already loaded, it has to be filled in:**

```bash
uv run scout data migrate                                # adds the column, empty
uv run python scripts/fill_longest_stays.py              # says what there is to fill in
uv run python scripts/fill_longest_stays.py --write      # fills it in, and drops both vector indexes
```

The script reads the listings file again and writes that one column, in one transaction. On
92,633 made-up listings it took 3 seconds. Loading the snapshot again would do as well, but
it builds every document again too, and one that comes out different loses its embedding.

If you use the vector indexes, build them again with `scout data index` (§ 6). Leave nothing else open on
that server while it builds, in any database. PostgreSQL does not use
an index built over rows that were just updated until every older transaction has ended, and the
build's own check then reports an index that is not used. It is good once they have.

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
- **Every listing gets a vector, or the command fails.** A listing with no vector has
  no distance, so it would be silently missing from every search. The command exits
  non-zero unless every listing has a vector, and until then `scout ask` refuses to run (§ 4). A listing with no document is reported separately, since
  `scout data docs` fixes it.

The defaults were measured on 8 CPU cores over 2,048 London documents:
48 documents/s at batch 32, 56 at 64, 55 at 128 and 53 at 256. Throughput stops
improving after 64, and 64 rows is about a second of work lost to an interrupt.

### Indexing

**A search needs no index** (§ 4). `scout data index` builds two over the same rows, for
`scout eval retrieval` to compare and for `SCOUT_SEARCH_METHOD=brindle_index`, and records each build
in `index_builds` (`migrations/0004`). The code is `src/scout/data/index.py`.

- **Brindle.** Its 30 key columns are the embedding,
  the 16 filter columns, and the 13 amenity booleans. Every filter but the longest
  stay (§ 4) is a key column, and none is an `INCLUDE` column. The amenity columns come from the
  code's list, the same one the retrieval layer pushes filters for. A column the
  index lacked would still filter correctly, but as a post-scan `Filter`, and
  recall would collapse without any error. So the build refuses when one of
  those columns is missing from `listings`. It also refuses when
  `SELECT DISTINCT indexed_column FROM amenities WHERE is_indexed` maps a
  spelling to a column the code does not know. A code column that no spelling in
  the snapshot maps to is indexed anyway, with a warning. It is false on every
  listing, and no backfill can change that.
- **pgvector HNSW, the baseline.** The baseline indexes the expression
  `(embedding::real[])::vector(384)` rather than a second column, so both
  indexes are built from identical vectors and there is nothing to keep in step.
  A generated column cannot work here. HNSW needs a fixed width, and the schema
  stores whatever width the model produces (the test fixtures use 3 and 8). The
  catch is that a query has to spell the expression exactly. Any other spelling
  plans an exact scan, and the baseline then looks perfect.
  `pgvector_embedding(dims)` is the only place the expression is written, and
  the command exits non-zero unless a filtered baseline query is ranked by the
  index.
- **The same parameters for both.** Both indexes use `m = 16` and
  `ef_construction = 64`. Both builds are single-threaded, and pgvector is held
  to `max_parallel_maintenance_workers = 0` to match. Both run with
  `maintenance_work_mem = 2GB`. Any difference the evaluation finds is then down
  to the filtering strategy, not to build effort or core count.
- **Key column order.** Brindle tests a node's attributes
  as a conjunction, in key order, and stops at the first atom that fails. So the
  order is: equality on lookup ids first (neighbourhood, property type, room
  type), then price and guest count, then the quality and size floors, then the
  stay constraints, and the bounding box last. Amenities come after all of
  these, in the order the code declares them. Next to a 384-dimension distance
  this is a small saving.
- **Refusals before anything is built.** The build refuses when a listing has a NULL
  embedding, because a ranked scan skips it silently. It refuses a vector of the
  wrong width, and one with a NaN or infinite component or zero length: pgvector
  rejects the first two partway through its build and silently leaves the third
  out of the index. It refuses when the amenity columns disagree, and when there
  would be more than 32 key columns, and it states that arithmetic. Each build
  runs its checks in the same transaction as the build itself, under a `SHARE`
  lock that keeps writers out and lets readers in. The build waits at most 30
  seconds for that lock, then names the reason (usually an idle transaction that
  holds a write) rather than hanging with every later writer queued behind it.
  `statement_timeout` is switched off for the build, so a default sized for
  queries cannot cancel it minutes in.
- **What would fail late is refused early.** The build refuses a database set up under
  other versions of the extensions than its server has (`docs/DEVELOPMENT.md` § 4), an `ef_search`
  above pgvector's 1000, a vector wider than the 2,000 dimensions pgvector's
  HNSW accepts, a missing extension, and a missing `index_builds` table. All
  of these are checked before Brindle builds, not discovered several minutes
  later. An advisory lock, keyed on the schema, lets only one
  `scout data index` run at a time against a schema, because two runs would
  drop each other's temporary indexes.
- **A rebuild never takes the index away.** Both replacements are built under
  temporary names beside the old pair, and readers go on using the old pair
  throughout. Each build commits on its own, and the command insists on an
  autocommit connection, so a late failure cannot roll back a build that took
  minutes. Then one short transaction drops both old indexes, renames both new
  ones into place, and records both builds. The Brindle index and its baseline
  therefore always change as a pair, and the newest `index_builds` rows always
  describe the live indexes. This swap is the only step that takes an exclusive
  lock. It waits at most 5 seconds for the lock and tries 6 times, so it never
  sits in the lock queue holding up every reader behind it. If the swap, or the
  baseline build before it, fails for any reason, including Ctrl-C, the
  finished builds are dropped and the previous pair stays as it was. If even the drop is refused, the error names
  the leftover index, and the next run drops it with the same bounded wait.
- **One `ef_search` for both.** Queries set `brindle.ef_search` and
  `hnsw.ef_search` to the same `SCOUT_EF_SEARCH`, and that value is recorded with
  the build. Left alone, pgvector would search at its default of 40 while Brindle
  searched at 100. pgvector accepts 1 to 1000, so the build refuses a larger
  value before it builds anything.
- **It checks its own result.** After the swap, the command explains a
  filtered query on the real table, as a JSON plan tree, with Postgres steered to an
  index. Left alone it may read a small table instead, which says nothing about the
  index. It exits non-zero unless the Brindle scan node carries every filter column in its own
  `Index Cond`, with no `Filter` and with the distance `Order By`, and unless
  the baseline query is ranked by the HNSW index. The new pair is already live
  by then, and a failed check says so.

One build of each on 92,633 made-up listings of 384 dimensions, both on one core, on a machine
doing a little else:

| Index | Key columns | Build | Size |
|---|---|---|---|
| `listings_embedding_brindle` (Brindle 0.5.0) | 30 | 84 s | 199.9 MiB |
| `listings_embedding_hnsw` (pgvector 1.0.0) | 1 | 33 s | 180.9 MiB |

Brindle stores the 29 attribute columns too, and comes out a tenth larger. The same rows took
Brindle 0.0.1 295 s and pgvector 0.8.0 34 s. On the London listings, Brindle took 92 s for 199.9 MiB
and pgvector 42 s for 180.8 MiB.

**Writing to an indexed table is slow.** Each row is linked into both graphs as it is written. Drop
the indexes before running `scout data load` or `scout data embed` over all the listings, and run
`scout data index` again afterwards.

## 7. State, the trace, and cost

Every run will get a `run_id` and a series of step records — one per node and one per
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

**Storing runs is planned and not built.** Today `scout ask` prints the human trace and
the run's total cost, and nothing is kept. Runs and steps will be stored in Postgres
(`runs`, `run_steps`) and written as one JSONL file per run under a gitignored directory,
so a trace survives a database that was torn down and rebuilt.

That record is meant as a first-class output, not debug logging. `--trace` will add the
step table, `scout trace <run_id>` will replay a stored run, and `scout runs --last 20`
will list recent ones. The evaluation will read the same records to report tool calls per query, searches per
query, how runs ended, invalid-argument rate, repeat rate, and dollars per query.

Prices live in a table in the code. Overriding it with a file (`SCOUT_PRICE_TABLE`) is planned,
because published prices change and a stale number in a report is worse than no
number. A model with no known rate raises rather than costing zero.

Traces can later be mirrored to LangSmith as well, from the scrubbed records above
and only when `LANGSMITH_API_KEY` is set. That is not built. Until it is, nothing goes
there: LangGraph would upload the raw state by itself if the environment had
`LANGSMITH_TRACING=true`, so `run_query` turns that off around every run
(`docs/DATA.md` § 5).

### What `scout ask` prints

`scout ask "<query>"` runs one query in the configured mode and prints how it went.
The mode is `SCOUT_MODE`, `agent` unless it is set, and `--mode agent` or
`--mode fixed` overrides it. The answer comes first (§ 3): at most three sentences, up to
three listings with any backup under what it gives up, what a guest wrote or the listing states
behind each reason, and which of the amenities asked for each one has.

Under it is how it was found. The trace says what Parse understood, what it could
not express, and any amenity the request only hinted at. Then it lists every tool call
in order: which tool, what it changed from the request, what came back, and how long it
took. Then come why the run stopped, what each search changed and found, the agent's
reasons in its own words, the listings, which of the request's filters they may not
meet, and what the run took and cost. An illustrative run, with
invented listings and figures:

```
Answer:      I read your budget as up to £90 a night. I may not have seen every place that fits, so
             there may be better ones. New places with no rating yet are left out.

  1  Garden flat on a quiet street
     £88 a night · whole place · Hackney · sleeps 2 · 1 bedroom · 4.95 from 19 reviews ·
     minimum stay 2 nights
     Amenities: lists Dedicated workspace.
     One guest called the street calm and slept with the windows open. It sleeps the two of you.
       Guest, May 2026: “A calm street, and we slept with the windows open.”
       Stored facts: Sleeps 2 guests.

If you could go £7 over your £90 a night:

  2  Bright flat by the park
     £97 a night · whole place · Hackney · sleeps 2 · 1 bedroom · 4.90 from 62 reviews ·
     minimum stay 2 nights
     Amenities: does not list Dedicated workspace.
     One guest could hear the main road in the morning, but found the bedroom at the back very
     quiet.
       Guest, May 2026: “You can hear the main road in the morning, but the bedroom is at the back
       and very quiet.”

How it was found

Query:       quiet flat for two in Hackney to work from, under 90 a night, rated 4.8, with wifi
Mode:        agent (Claude chooses each step)
Parsed:      neighbourhoods=[Hackney], room_types=[Entire home/apt], max_price=£90,
             min_accommodates=2, min_rating=4.8
Search text: "quiet flat"
Unsupported: "with wifi" (Scout has no filter for wifi)
Suggested:   Dedicated workspace. Hinted at and not asked for, so not required

 #  Tool             Filters, compared with the request               Came back                 Took
 1  count_matches    as asked                                         2 matches                71 ms
 2  field_stats      price: without max_price                         median £128, from £41    44 ms
                                                                      to £640, over 396 of
                                                                      412 listings
 3  count_matches    max_price £90 → £115                             14 matches               41 ms
 4  search_listings  max_price £90 → £115                             5 listings (limit)      336 ms
                     every searchable listing was checked: these are the closest
                     leaves out listings that do not state their price or rating

Stopped:     the agent decided it was done (finished)
Searched:    step 4, max_price £90 → £115: 5 listings (limit)
Agent says:  Under £90 the choice was only two places, while half of the well rated flats in Hackney
             cost more than £128, so a small step up in price opened up the most.
Results:     5 listings, closest first. A search stopped at its limit of 5, so more may match.
Not met:     max_price=£90. The search loosened these, so some listings here may not meet them

   #  Distance (lower is closer)
   1   0.592  Bright flat by the park
              £97/night · sleeps 2 · 1 bedroom · 4.90 from 62 reviews · Entire home/apt · Hackney
   2   0.604  Top floor flat with a view
              £112/night · sleeps 2 · 1 bedroom · 4.86 from 41 reviews · Entire home/apt · Hackney
   3   0.611  Garden flat on a quiet street
              £88/night · sleeps 2 · 1 bedroom · 4.95 from 19 reviews · Entire home/apt · Hackney
   4   0.623  Small flat near the canal
              £104/night · sleeps 2 · 1 bedroom · 4.81 from 133 reviews · Entire home/apt · Hackney
   5   0.640  Converted workshop, one bedroom
              £115/night · sleeps 2 · 1 bedroom · 5.00 from 4 reviews · Entire home/apt · Hackney

Took:        14.1 s: parse 1.4 s, 4 tool calls 492 ms (1 of them a search), the answer 4.2 s
             (ranking 15 ms, reviews 11 ms, the model 4.2 s), and the rest waiting for the agent to
             choose
Cost:        $0.00266 for 7 model calls: 1 to parse ($0.00013), 5 by the agent ($0.00189), 1 for the
             answer ($0.00064)
Tokens:      8,020 input, 4,300 written to the cache, 23,500 read from the cache, 2,170 output
Startup:     5.8 s before that, loading the embedding model and connecting to the database
```

A test renders that run and compares it with the text above. `Search text` is what
Parse wrote. The agent may rank by words of its own, and a step that does says which.

**Filters are compared with the request, not with the step before**, so each line
says on its own how far the search had moved from what was asked. A listing the
agent opened is named by its place in the results, never by its id. A refused call
says what was wrong with it, and a repeated one that nothing ran.

**It says whenever a result is weaker than it looks**: listings left out because they
do not state a value a filter needs, a median taken over only the listings that state
theirs, and a search that stopped at its limit, which is not a count of matches. Under each
search it says that every listing was checked, and so that these are the closest or that no others match.

A search with Brindle's index (§ 4) can be weaker, and the trace says how. When
the index came back short it says what the index had found, and that every listing was
then checked. When Postgres answered by reading every listing, it says that the index
was not used. If a short search was not checked, because the check is turned off or
the query ran out of time, it says that more may match, and why: the index can miss some,
or a condition was checked after the scan. A search that filled its
limit with a condition checked after the scan is marked too, because a closer match may be
missing: with Brindle 0.0.1, on the 3,000-row test table, one such filter found 86% of the closest 10.

**`Not met` is there however the run ended**, because `finished` does not mean that
enough was found, or that nothing was given up. It is worked out by code
(`unmet_filters`, § 2). When every filter was kept, the line says that instead.

**In fixed mode** the same table shows each search, each count of a filter it could
loosen, and between them which one it did loosen, with the counts either side. The
closing line is written by code, so it is labelled `In short` rather than
`Agent says`.

**What Parse, the agent and the answer cost are kept apart**, in calls and in dollars.
Dollars are printed to a thousandth of a cent, because a parse read from the cache
costs about $0.00008, and the parts are rounded so that they add up to the total. An agent
run that ended as `timeout`, and any run whose answer timed out, reports its cost as a
floor, since a model call that was cut off may have been billed. A tool call that
was cut off leaves no record, so a run that timed out says that one may be missing
from the table, and that some of its time may have gone there.

The startup line is kept apart from the run's own time. A one-shot `scout ask`
pays it on every call, and a long-lived process such as the evaluation harness
pays it once, so folding it into the run would make neither number true.

`--redact` prints the same answer and trace with each listing's name, the reasons, what
guests wrote, any `near` filter's point, the search text the agent wrote and the closing
explanation left out, and makes `--json` leave out the same and the ids. The explanation goes in both modes,
though only the agent's could quote a listing, so that there is one rule. A failure
under `--redact` names only the step and the error's type, and log output is
withheld. It is what gets pasted into a public issue or PR (`docs/DATA.md` § 4).

It exits `0` when the run completes, including when a limit ended it or the search
returned nothing, since an empty result is a result. It exits `1` when the run
cannot complete: the database cannot be reached or searched, the encoder cannot load,
Parse fails validation twice, a call to Claude fails, a search cannot run, or the
graph does not end when it should. The reason goes to stderr, together with what
the run had already spent at the API, and stdout stays empty. That holds when a run
finished and only printing it failed. After a call that timed out the spend is
reported as a floor, since it may have been billed. It exits `2` when it is
asked for something it cannot do: a blank query, a mode that does not exist,
`--no-relax` in agent mode, whichever of the flag and the setting chose it, settings
that cannot be used, or `--trace`, whose milestone has not landed. It exits `130`
when interrupted while the run is loading or running. Once the graph has started,
the spend so far is reported as a floor, since a call in flight may have been billed
without being recorded. It exits `141` when the reader closes the pipe before the
output is written, as `| head` does, which is the code a process killed by `SIGPIPE`
reports.

A run that cannot finish is refused before anything loads or is billed. That
covers the default `SCOUT_LLM_BACKEND=fake`, which answers only scripted calls,
a missing `ANTHROPIC_API_KEY`, and a `SCOUT_MODEL_PARSE`, a `SCOUT_MODEL_ANSWER` or, in
agent mode, a `SCOUT_MODEL_AGENT` with no published rate, whose calls would be billed and then
could not be priced. Everything else a query needs is loaded before Parse runs, so
listings with no embedding or a missing embedding extra cost nothing at the API either.

**Without the CLI**, `run_query(query, services)` in `src/scout/graph/build.py` runs
one query and returns its `RunResult`, which is what the trace and the JSON are made
from. The mode is `services.settings.mode`, so what a run is recorded as is always
what ran. One set of services can run every mode: replace its settings and keep the
pool and the encoder. Settings that decide how a search runs, such as
`SCOUT_SEARCH_METHOD`, are fixed when the services open, and the function's docstring
lists which can change between runs.

#### The `--json` shape

`--json` prints the same run as a stable, public shape rather than the graph's
internal state. The evaluation harness will read it. The bug-report template
asks for it run with `--redact`, which leaves out each listing's name and both
its ids and marks the document `"redacted": true`. Titles are host-written, some
carry the host's first name, and either id leads back to the listing. That
redaction is built from allowlists, so it fails closed (`docs/DATA.md` § 4).
`schema_version` changes whenever a key is removed or renamed or changes
meaning. Adding a key does not change it. Lookups appear as names, never ids.
Every filter field is present in every filter set, as `null` or `[]` when
unconstrained, so a consumer reads the same keys from every run. The one left out is
the length of stay a search was held to (§ 2): it is `parse.filters.max_minimum_nights`,
or the search's own when that is `null`. Each
candidate's coordinates are left out. Inside Airbnb offsets them so a listing
cannot be pinpointed, and a pasted bug report is no place for them.
`tests/unit/test_trace.py` fails if the example below and the real output
disagree on any key.

```json
{
  "schema_version": 3,
  "scout_version": "0.0.1",
  "redacted": false,
  "query": "quiet flat for two in Hackney or Islington under 150 a night with wifi",
  "mode": "fixed",
  "parse": {
    "filters": {
      "neighbourhoods": ["Hackney", "Islington"],
      "room_types": ["Entire home/apt"],
      "property_types": [],
      "min_price": null,
      "max_price": 150.0,
      "min_accommodates": 2,
      "min_bedrooms": null,
      "min_beds": null,
      "min_bathrooms": null,
      "max_minimum_nights": null,
      "min_rating": null,
      "min_location_score": null,
      "min_reviews": null,
      "instant_bookable": null,
      "host_is_superhost": null,
      "amenities": [],
      "near": null
    },
    "semantic_query": "quiet flat",
    "suggested_amenities": [],
    "unsupported_constraints": [
      {"constraint": "with wifi", "reason": "Scout has no filter for wifi", "kind": "amenity"}
    ],
    "ungrounded": [
      {"field": "amenities", "value": "Wifi"}
    ],
    "responses": [
      {"raw_output": "{\"max_price\": 150, ...}", "error": null}
    ],
    "latency_ms": 840.2
  },
  "attempts": [
    {
      "filters": {
        "neighbourhoods": ["Hackney", "Islington"],
        "room_types": ["Entire home/apt"],
        "property_types": [],
        "min_price": null,
        "max_price": 150.0,
        "min_accommodates": 2,
        "min_bedrooms": null,
        "min_beds": null,
        "min_bathrooms": null,
        "max_minimum_nights": null,
        "min_rating": null,
        "min_location_score": null,
        "min_reviews": null,
        "instant_bookable": null,
        "host_is_superhost": null,
        "amenities": [],
        "near": null
      },
      "semantic_query": "quiet flat",
      "limit": 20,
      "ef_search": null,
      "branches": [
        {"branch": {}, "rows": 20, "latency_ms": 61.8, "from_index": false}
      ],
      "post_filter_columns": [],
      "null_excluding_columns": ["price_gbp"],
      "index_rows": null,
      "exact": true,
      "rows": 20,
      "embed_ms": 75.4,
      "latency_ms": 141.9
    }
  ],
  "candidates": [
    {
      "id": 4711,
      "source_listing_id": 1234567,
      "name": "Bright flat by the park",
      "distance": 0.592,
      "neighbourhood": "Hackney",
      "room_type": "Entire home/apt",
      "property_type": "Entire rental unit",
      "price_gbp": 147.0,
      "accommodates": 2,
      "bedrooms": 1,
      "beds": 1,
      "bathrooms": 1.0,
      "minimum_nights": 2,
      "rating": 4.9,
      "location_score": 4.8,
      "number_of_reviews": 62,
      "instant_bookable": null,
      "host_is_superhost": false
    }
  ],
  "tool_calls": [],
  "relaxations": [],
  "stop_reason": "finished",
  "explanation": "Found 20 listings in 1 search. Every filter was held as asked.",
  "unmet_filters": [],
  "answer": {
    "opening": ["I searched up to £150 a night."],
    "recommendations": [
      {
        "candidate": 1,
        "meets_request": true,
        "trade": null,
        "price": "£147 a night",
        "amenities_listed": [],
        "amenities_not_listed": [],
        "reason": "One guest found the street quiet at night, and it sleeps two.",
        "quotes": [
          {"passages": ["The street is so quiet at night."], "written": "2026-05-02"}
        ],
        "facts": ["Sleeps 2 guests."],
        "reason_dropped": null,
        "has_reviews": true
      }
    ],
    "no_reasons": null,
    "cut_short": false,
    "reasons_dropped": [],
    "evidence_dropped": [],
    "rank_ms": 15.2,
    "reviews_ms": 11.4,
    "write_ms": 4210.0
  },
  "usage": {
    "calls": [
      {
        "label": "parse",
        "model": "claude-haiku-5-5",
        "input_tokens": 24,
        "output_tokens": 128,
        "cache_read_tokens": 1736,
        "cache_write_tokens": 0,
        "cost_usd": 8.376000000000001e-05
      }
    ],
    "input_tokens": 24,
    "output_tokens": 128,
    "cache_read_tokens": 1736,
    "cache_write_tokens": 0,
    "cost_usd": 8.376000000000001e-05
  },
  "elapsed_ms": 1204.7
}
```

The example leaves `tool_calls` and `relaxations` empty to stay readable. Their
shapes follow below. A real run nearly always has tool calls. One can end without any,
if the agent finishes without calling a tool or a limit ends the run first.

| Key | Meaning |
|---|---|
| `mode` | `agent` or `fixed`: which graph ran |
| `parse.suggested_amenities` | Amenities the request hints at without asking for, each with a filter. None was applied by Parse, and a listing without one still meets the request |
| `parse.unsupported_constraints[].kind` | The sort of ask, as Parse labelled it: `dates`, `named_place`, `amenity`, `currency`, `quality` or `other`, or as code did: `kind_of_place`. It decides what the answer says it could not check |
| `parse.ungrounded` | Names the model emitted that the vocabulary does not hold. Each one is also listed in `unsupported_constraints`, and none reaches SQL |
| `parse.responses` | Every Parse call in order, with the model's raw output. The accepted call comes last, and a rejected one carries the `error` that was fed back to the model |
| `attempts[].exact` | Whether every listing was checked. The candidates are then the true closest, and if `rows` is below `limit`, they are all that match. Always `true`, unless `SCOUT_SEARCH_METHOD=brindle_index` (§ 4) |
| `attempts[].branches` | One entry per statement that ran: one, unless Brindle's index was to be searched. Then `branch` is the disjunction value the statement pinned, such as `{"neighbourhood": "Hackney"}`, and `{}` when there was nothing to fan out or more to fan out than the cap allows. `from_index` is `true` when that index was seen to answer it, `false` when every listing that matches was compared, and `null` when neither was seen |
| `attempts[].ef_search` | How hard Brindle's index was set to look, and `null` when it was not to be searched |
| `attempts[].index_rows` | What that index found by itself, in the branches it answered, after merging, deduplicating and truncating to `limit`. `null` when it was seen to answer none |
| `attempts[].rows` | Candidates returned. When it equals `limit`, the pool is full, and that is not a count of matches |
| `attempts[].post_filter_columns` | Conditions checked after a scan of Brindle's index rather than inside it. Unless `exact`, a short result does not mean fewer listings match. `maximum_nights` is here for every such search with a length of stay (§ 4) |
| `attempts[].null_excluding_columns` | Nullable columns a condition was applied to. Listings with no value were excluded |
| `attempts[].latency_ms` | The whole search, embedding and any check of every listing included. Compare it only between attempts that agree on `exact` |
| `candidates` | Every distinct listing the run's searches returned, each once, with nothing cut. A listing found twice is kept as the later search returned it. When every search used the same text they are closest first. Otherwise the latest search's come first, in its order, then those only an earlier search found, most recent first |
| `candidates[].distance` | Cosine distance to the text of the search that found the listing, where smaller is closer. Compare two only when their searches used the same `semantic_query`. `null` in any other candidate field means the source did not publish the value |
| `tool_calls` | Every call either mode made, in order. Each `search_listings` that ran, one neither refused nor repeated, is one entry of `attempts`, in the same order |
| `relaxations` | What fixed mode loosened, in order. `[]` in agent mode, whose changes are in the filters of its calls |
| `stop_reason` | Why the run ended: `finished`, `tool_budget`, `search_budget`, `cost_ceiling`, `timeout` or `error` (§ 2). `finished` does not mean that enough was found |
| `explanation` | The run's closing words. In agent mode the agent's own, and `null` when a limit or an error ended the run first. In fixed mode written by code, and always there. Left out by `--redact` in both |
| `unmet_filters` | The request's filters, by name, that some candidate may not meet, whatever the `stop_reason`. All of them when there are no candidates |
| `answer.opening` | What comes before the first listing: at most three sentences written by code (§ 3). It can quote the request. `[]` when there is nothing to add |
| `answer.recommendations` | At most three: main picks, then backups, each best first. `[]` when nothing was found |
| `answer.recommendations[].candidate` | Which listing: its place in `candidates`, from 1 |
| `answer.recommendations[].meets_request` | Whether it meets every filter Parse set. `true` is not "everything asked for": see `parse.unsupported_constraints` |
| `answer.recommendations[].trade` | What the guest gives up by taking it, as its heading reads: "If you could go £12 over your £90 a night". `null` for a main pick. A backup can still have `meets_request` true: a room, when the guest named no kind of place and a whole one meets every filter |
| `answer.recommendations[].price` | Written by code in the terms the guest asked in, with the total first when a length of stay was given. |
| `answer.recommendations[].amenities_listed`, `amenities_not_listed` | What the listing lists of the amenities the request asked for or hinted at, by our name for what is there, and those it has nothing of. One it has under no name of ours is in neither |
| `answer.recommendations[].reason` | The model's words, checked. `null` when it wrote none, or none that could stay. Left out by `--redact` |
| `answer.recommendations[].quotes`, `facts` | What the reason rests on: sentences from the scrubbed reviews, one entry for each guest, and stored facts. `quotes` is left out by `--redact` |
| `answer.recommendations[].reason_dropped` | Why the reason was thrown away, if one was: `blank`, `too_long`, `no_evidence`, `misquoted`, `miscounted` (it speaks of more guests than there are reviews behind it), `price` or `contact` |
| `answer.no_reasons` | Why code wrote the whole answer, or `null`: `cost_ceiling`, `no_time`, `timed_out`, `refused`, `cut_short`, `unreadable` or `call_failed` |
| `answer.cut_short` | `true` when the model ran out of room and the recommendations after these were lost |
| `answer.reasons_dropped`, `evidence_dropped` | Every reason and every piece of evidence thrown away, by kind, those for listings not recommended included. A second reason for a listing that has a good one is passed over and not counted. When no recommendation named a listing that was sent, `reasons_dropped` is empty and `no_reasons` is `unreadable`, or `cut_short` if the reply was. A reason about a listing that was not sent is an `unknown_listing`. Evidence is dropped as `no_such_document`, `another_listing`, `not_found`, `too_short`, `part_of_a_fact`, `contact` or `too_many` |
| `answer.rank_ms`, `reviews_ms`, `write_ms` | How long the answer's three parts took. `write_ms` is `null` when the model was not asked |
| `redacted` | `false` here. With `--redact`, `true`, and the document is built from the allowlist `POSTABLE` in `src/scout/graph/trace.py`. Each candidate keeps only its rank (its position), distance and the fields a filter tests. Each tool call keeps its tool name, the arguments named in the filter vocabulary with their values as they ran, the numbers that came back, and the kind of any mistake. Coordinates, `explanation`, each reason, what guests wrote, and every attempt's and tool call's search text are left out (Parse's is kept as `parse.semantic_query`), as is any key, at any depth, that the allowlist does not name. A list item it cannot keep stays as `null`, so positions hold. It keeps the same `schema_version` and is that shape *minus* what was left out, so a consumer checks `redacted` before relying on a field |
| `usage` | Every priced call, then the totals. All counts come from the API response, never from an estimate, and `output_tokens` includes any thinking. A call's `model` is the one the API says served it. For an alias such as `claude-haiku-4-5` that is the dated snapshot. `claude-haiku-5-5` has no dated snapshot. The figures in the example show the shape of a call that read Parse's prefix from the cache, priced at Haiku 5.5's rates. They are not a recorded run. Costs are printed as Python floats, so small ones appear in exponent form |

##### One tool call

Both modes record a tool call through one function, `ToolCall.from_outcome` in
`src/scout/graph/state.py`, so the evaluation reads the same shape from either.
Here is a count that ran, then a search that was refused:

```json
[
  {
    "name": "count_matches",
    "arguments": {"max_price": 150.0, "min_accommodates": 2, "neighbourhoods": ["Hackney"]},
    "result": {"count": 57},
    "error": null,
    "latency_ms": 41.7,
    "repeated": false,
    "turn": 1
  },
  {
    "name": "search_listings",
    "arguments": null,
    "result": null,
    "error": {"code": "unknown_name", "fields": ["neighbourhoods"]},
    "latency_ms": 0.3,
    "repeated": false,
    "turn": 2
  }
]
```

| Key | Meaning |
|---|---|
| `name` | The tool, or `<unknown tool>` for one that is not offered |
| `arguments` | The arguments as they ran: validated, every name checked against the vocabulary, in canonical form. `null` for a refused call, whose arguments may hold a value no record should keep |
| `result` | Counts and measurements only, never a listing's name or id or a review's text. `search_listings` gives `returned` and `limit`, `count_matches` gives `count`, `field_stats` gives `matches`, `non_null`, `min`, `median` and `max`, `get_listing` gives `amenities` (how many it lists), and `get_reviews` gives `returned` and `stored`. `null` for a refused call. A search's full record is in `attempts` |
| `error` | `null` for a call that ran. Otherwise the refusal's code and the arguments at fault (§ 2). The refusal's message is left out, because it can quote what the model sent |
| `latency_ms` | `0` for a repeated call, which ran nothing |
| `repeated` | `true` when an identical earlier call answered this one, so nothing ran |
| `turn` | Which of the agent's model turns asked for the call, from 1. `null` for a call no model asked for |

##### One relaxation

Only fixed mode has these:

```json
[
  {
    "reason": "raised max_price from £150 to £172.5 (matching listings: 2 before, 9 after)",
    "filters": {"max_price": 172.5, "...": "every other filter, as in an attempt"},
    "matches_before": 2,
    "matches_after": 9,
    "searched": true
  }
]
```

| Key | Meaning |
|---|---|
| `reason` | What was loosened, from what and to what, written by code. It reads as done even when it was not: see `searched` |
| `filters` | The whole filter set afterwards |
| `matches_before`, `matches_after` | Exact counts either side of the change, not what a search returned |
| `searched` | Whether a search went on to use it. `false` only for the last one, when time ran out first |
