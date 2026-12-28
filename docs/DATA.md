# Data: source, terms, and the privacy rules Scout enforces

Scout searches [Inside Airbnb](https://insideairbnb.com/get-the-data/) data. This
document is the contract for how that data is obtained, what Scout keeps, and what
it deliberately throws away. **These are constraints, not preferences** — a change
here needs a deliberate decision, not a convenient refactor.

---

## 1. Getting the data

Scout ships **no data**. You download it yourself, once.

1. Go to <https://insideairbnb.com/get-the-data/> and find **London**.
2. Download two files:
   - **Detailed Listings data** — `listings.csv.gz`
   - **Detailed Review Data** — `reviews.csv.gz`
   (The smaller "summary" files are not enough: Scout needs `description`,
   `amenities`, and the `review_scores_*` columns.)
3. Put them under `data/london/` and point `.env` at them.
4. Note the **snapshot date** shown on the page into `SCOUT_SNAPSHOT_DATE`. It
   goes into the evaluation report, because listing IDs are not stable between
   snapshots and a relevance label without a date is meaningless.

The load script reads **local files only**. Nothing in Scout fetches from Inside
Airbnb at runtime, and nothing should be changed to do so — their community
guidelines ask users to download once rather than re-fetch, and to not scrape the
site.

Verify the column names against the file and the
[data dictionary](https://docs.google.com/spreadsheets/d/1iWCNJcSutYqpULSQHlNyGInUvHg2BoUGoNRIGa6Szc4)
before relying on them. Inside Airbnb changes its schema between snapshots; a
column this repo assumes may have been renamed.

## 2. License and attribution

Inside Airbnb data is licensed **[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)**.
Attribution is required, and Scout carries it in four places: the README, the
`NOTICE` file, `docs/FIRST_RUNS.md`, and any UI or demo that displays results. If you
add another surface that shows listings, it needs the attribution too.

Inside Airbnb describes itself as a mission-driven housing-advocacy project.
Scout is a **guest-side search demo**. It does not build features aimed at hosts
or at optimizing listings for revenue, and it should not start.

## 3. Never commit the data

`data/` and `eval/labels/` are gitignored from the first commit. That covers:

- the raw CSVs,
- anything derived in bulk from them (database dumps, extracted tables, parquet),
- **the embeddings** — a 384-dimensional vector per listing is derived data and
  redistributing it is still redistributing the corpus,
- relevance labels, which reference listing IDs from one specific snapshot.

Individual listings and short review excerpts **may** appear in answers, the
README, `docs/`, and the demo recording, with attribution. The line is between
*illustrating* results and *republishing* the corpus.

## 4. Personal data: dropped at load time

These fields exist in the source files and **never reach Scout's database**. They
are dropped during parsing, before the first `INSERT` — not nulled afterwards,
not stored "just in case".

| Source column | Why it is dropped |
|---|---|
| `host_id` | Identifies a person |
| `host_name` | A personal name |
| `host_about`, `host_thumbnail_url`, `host_picture_url` | Personal profile content |
| `host_url`, `listing_url` | Resolve back to a profile |
| `host_profile_id`, `host_profile_url` | Added by a later snapshot; resolve to a profile |
| `reviewer_id` | Identifies a person |
| `reviewer_name` | A personal name |

`host_is_superhost` **is** kept. It is a property of the listing's service level,
not a personal detail, and it is a filter guests genuinely use.

### Review text

Review bodies are kept, because citing a real guest is the point of the Answer
node. But guests write names into reviews constantly ("Maria was a wonderful
host"). So:

- A best-effort scrubbing pass, `scrub_personal_names` in
  `scout/data/document.py`, removes probable personal names from review text
  **before embedding**, and before review text is shown to anyone. Both go
  through one function, `review_display_text`, which scrubs the raw text and
  then strips its markup, the order the error rates below were measured in.
  Its callers are the document template and the one function that reads a
  listing's reviews to show them, which serves both the agent's `get_reviews`
  tool and the evidence gathered for an answer. `scout eval label` shows a
  person the same excerpts through the same code. The stored review keeps its
  text, because it is stored to be cited.
- It is **best-effort and described that way**. It is tested against
  real-shaped cases in `tests/unit/test_scrubber.py`, and its error rates,
  measured on the snapshot's own review text, are below.
- It is one function with one call path, and `tests/unit/test_privacy_audit.py`
  fails if a second scrubber appears, or if anything but
  `review_display_text` calls this one. If you find another place review
  text reaches a user, route it through the same function.

#### How the scrubber decides, and how often it is wrong

It is a capitalization heuristic with an exception vocabulary, because no list of
names could keep up with London's hosts. A name gazetteer was considered and set
aside: names that are also words ("Will", "Hope", "June") are where both
approaches fail, and a gazetteer misses every name it does not contain. A
capitalized word is taken for a name when all of the following hold:

- it is not in the vocabulary of places, brands, calendar words and everyday
  words (`scout/data/name_vocabulary.py`), curated by reading the most frequent
  capitalized words in review text;
- it is not part of a place name, either before a place word ("Hyde Park",
  "Stamford bridge", "King's Cross") or after a place prefix ("St Pancras");
- it sits mid-sentence, or it starts a sentence and is followed by a word people
  are followed by ("Natasha was", "Maria's", "Maria Lopez") or by another name
  in a list ("Anna, Ben and Theo").

German capitalizes every noun, so in a German review the word also needs a cue in
front of it ("Gastgeberin Anna", "mit Anna war"). A name that is also a London
place (Victoria, Angel, Chelsea) is kept after a location preposition ("close to
Victoria") and removed otherwise. A removed name becomes `[name]`, a possessive
keeps its suffix, and a first name and surname become one placeholder.

**Measured** on 22,338 reviews, a 1% random sample of the 2,241,353 rows in the
2026-06-19 London file. The vocabulary was curated on two other, disjoint 1%
samples, so these numbers come from text the scrubber was not tuned on. Ground
truth is the one name that can be checked automatically. The source file still
carries `host_name`, so a scratch script outside the repository read it into
memory to score each review and printed only aggregates. Nothing from it was
stored or committed.

| | |
|---|---|
| **Recall**: mentions of the host's first name that were removed | **96.5%** (8,959 of 9,285) |
| Recall, leaving out hosts whose recorded name is itself a vocabulary word ("The", "London") | 97.4% |
| Reviews changed | 47.3% (10,577) |
| Words removed | 17,566, of which 66.3% were the host's or the reviewer's own name |
| Of the rest, hand-labelled sample of 150 | 42% other people (co-hosts, partners, cleaners, pets), 58% not names |
| **Estimated precision** | **about 80%**: roughly one removed word in five is not a name, about 0.15 per review |

Hosts with more than three listings were left out of the recall figure, because
their "name" is usually a company ("Sonder", "Veeve"). The hand-labelled sample
was drawn before the last three rules: a first name joined to the surname after
it at the start of a sentence, hyphenated names ("Min-Ho"), and "thanks to
Victoria", along with sign-offs and "Maria, thank you". Together they change
the unlabelled pool by 18 removals, 0.3%. Every figure was measured on the raw
review text, which is what the scrubber sees on the way to the embedding: the
template scrubs first and strips markup after, so a `<br/>` still ends a
sentence, and the display path will see the same thing.

The rule for a list of names was added on 2026-12-26, after a first name that opened
one ("the kids: Anna, Ben") was seen in a review on its way to the model. The figures in
the table are from before it. Measured on another 1% sample, 22,544 reviews:

- Recall went from 96.80% to 96.89%, which is eight more of 9,168 mentions. The host is
  rarely the one who opens a list, so recall says little about it.
- 24 more words were removed. 19 are the first name of at least five hosts or reviewers in
  the snapshot, and 4 are the first name of none.
- No word was put back, there or in one review in five of the whole file (448,271).

"Luckily, Natasha was home" has the same shape as a list. So the rule leaves alone 94
words that open a sentence that way (`SENTENCE_OPENERS`), some of them read from reviews
outside that sample.

**What it misses**, which is the part that matters for privacy:

- names written in lower case ("thanks maria") or all in capitals ("MARIA"), which
  read as acronyms;
- names that are also months, places or everyday words at the start of a
  sentence ("June was a great host", "Victoria" after "to");
- names in scripts without capital letters: Chinese, Korean, Arabic, Thai;
- a host's name that starts a sentence with nothing person-shaped after it
  ("Paul. Great flat."), unless it is the last word of the review, where it
  reads as a sign-off and is removed;
- the first name of a list that opens a sentence, when a word, a dash or a line
  break stands between it and the next name ("Anna Smith, Ben Jones", "Anna,
  June and Theo", "Anna - Ben").

**What it removes that it should not:** sentence-initial nouns followed by "is" or
"and" ("Patio was", "Bedding and towels"), words in short German reviews too
brief to be recognised as German, businesses and places the vocabulary has
not heard of ("Folklore", "Tooting Bec"), and an unfamiliar word that opens a
sentence before a comma and a name ("Croissants, Natasha made them"). Each costs a word of signal in the
embedding, not a privacy leak. Where the rule could favour one side, it favours
removal. An experiment that would have cut about 110 false positives also cost
1.4 points of recall, and it was dropped.

**Host names outside reviews.** A host sometimes writes their own first name
into the listing. It appears in the description of **0.87%** and the title of
**0.58%** of all 92,633 listings, counting only hosts with at most three
listings, so that a company's name in its own blurb is not counted. It is mostly
as an introduction ("Hi, I'm Sarah"), a sign-off, or "Sarah's Flat". These
fields are the host's own text, stored since the load landed, and they are
embedded as written. Neither fix that was measured works:

- Running this scrubber over titles and descriptions would remove 53,155 title
  words and 107,073 description words, of which only 1,114 and 2,642 are the
  host's name. It would still miss 60% of the title mentions and 37% of the
  description ones. Marketing copy capitalizes everything ("Double", "Luxury",
  "Enjoy").
- Narrow patterns ("I'm X", "my name is X", "X's Flat") catch almost none of
  them. Measured over every host, they find the name in 3% of the descriptions
  and 4% of the titles that contain it, and what they do catch is the host's
  name only 42% and 5% of the time. In titles they mostly catch places
  ("King's Cross", "Earl's Court").

So host-written fields are not scrubbed. **Decided on 2026-12-01: titles are
displayed, but kept out of anything posted publicly.** `scout ask` prints
listing titles in the terminal and in `--json`. They are the host's own
published copy, and results without them cannot be read. **`scout ask
--redact`** produces what may be posted instead, as a trace or with `--json`: no
listing names, and no listing ids. `source_listing_id` is Airbnb's own room id,
and `airbnb.com/rooms/<id>` is the very `listing_url` the table above drops
because it resolves back to a profile. Scout's own `id` is no safer to post. The
load inserts listings in Airbnb-id order into an identity column, so on a fresh
load `id` follows the Airbnb-id order of the listings that loaded. With the
snapshot date the bug report asks for, that comes close to a lookup: only the
few rows the load rejected shift it. Scout stores both ids, to match reviews to
listings and reloads to rows, and nothing posted needs either. **The JSON
redaction fails closed.** `redact_for_posting` in `src/scout/graph/trace.py`
builds the redacted document from one allowlist over the whole of it, rather
than deleting the fields known to be risky. A key the output gains later, at any
depth -- a tool call's listing id, a listing description, an answer that quotes
a title -- is left out until someone decides it is safe to post, and so is a
value of a shape the allowlist does not expect. Search text in an attempt or a
tool call is left out too, because in the agent loop the agent writes it after
reading titles (Parse's, which never sees a listing, is kept), and so is every
coordinate: a `near` filter keeps only its radius. Values under a kept key are
kept as written. A tool call's filter arguments are the agent's own, so an agent
that wrote a listing's name into a neighbourhood list would get it through if
they were recorded as sent. They are not. Each call's arguments are recorded
after the tool has validated and grounded them, and for a call the tool
refused, only the kind of mistake and which fields were at fault -- never the
rejected values, nor the error's text, which can quote them. Of what a tool
returned, the record keeps counts and measurements only. A test in
`tests/unit/test_privacy_audit.py` runs an agent that reads a title and then
tries to pass it on. **The agent's closing explanation is its own words too**, and
nothing checks them, so `--redact` leaves it out of the JSON and of the trace. It
does the same in fixed mode, where code writes the explanation and it could not
quote a listing, so that there is one rule to remember and to test. **The answer's reasons
and the guests' words under them go too.** The reasons are written after reading reviews,
and the scrubber is best-effort. What stays of the answer is what code wrote or counted,
what a guest gives up by taking a listing included, the stored facts, and any words of the
request itself that it says it could not check. **One quotation is
published on purpose:** `docs/FIRST_RUNS.md` has the closing words of one real run (owner's
decision, 2026-12-26), checked first to name no listing
or host, with the details of a single listing cut. That is not a rule for others: each
would need the same. The plain trace
cannot fail closed the same way, because it is drawn by code rather than built from
the allowlist. With `--redact` it leaves out listing names, the search text the
agent wrote, the explanation and a `near` filter's point, and it prints no ids
either way: a listing the agent opened is named by its place in the results. A test
renders it, in both modes, for a run carrying a title with a host's name, a search
in the agent's words around a listing's point, an explanation that names the host
and a tool call by listing id, so a section that prints any of them without
honouring `--redact` fails. **Errors
and logs fail closed too.** Under `--redact`, an error on stderr names only the
step that failed and the error's type, never its text, because the text can
quote the query, the search text or a value the database rejected. That holds
for errors nobody anticipated as well, from reading the settings to printing the
output: one no handler expects still ends the command non-zero, with its type
alone. While the command runs, setup and output included, log output at every
level and Python warnings are withheld (cleanup warnings too), and the
tracebacks Python prints for a background thread or an exception it had to
ignore print only the error's type, so the guarantee does not depend on what
every future log call prints. Outside it: a library writing to stderr directly
(the embedding model's progress bar is the one today, and it carries no
listing), a `SystemExit` raised with a message, and anything Python prints after
the command has returned, such as a thread still running or an object whose
clean-up fails at shutdown. Scout does none of these with listing text today. A
rerun without the flag shows all of it locally. What remains -- each candidate's
rank, distance and price, the filters and every attempt -- is what a bug report
needs. Two templates ask for Scout's output to be posted in public, and both ask
for `--redact`: the bug-report template, in a note at its top, in its trace and
log fields, and in its privacy checkbox; and the PR template, where verification
output is pasted, in its instructions and its privacy checkbox. **This keeps
names and identifiers out of the issue text. It is not anonymisation.** A
listing's remaining fields (neighbourhood, price, rooms, rating, review count)
usually match a single row of the public Inside Airbnb file for the stated
snapshot. The listing itself is public data, so anyone who deliberately
re-identifies it learns what is already published. What the templates ask
contributors to keep out is a host's name, or a one-step path to it, in a public
issue or PR for anyone skimming it. They ask, and the required checkbox is the
poster's own word: nothing can enforce what a person pastes, and a trace run
without `--redact` still names listings. A redaction that removed the details as
well would leave a bug report with nothing to debug.
**Decided on 2026-12-03: descriptions are not shown to the agent.** They are embedded,
so they still shape a search, but `get_listing` leaves them out. The agent
judges a listing from its title, its fields, its amenity list and its scrubbed
reviews. It has little need of them. They cannot be cleaned (above). They are
long text a host controls, which could be written to steer the agent. And once
run traces are stored, text that has been shown is harder to take back. The cost
is that a detail found only in a description cannot be checked, which matters
most for a listing with no reviews. The answer's model is not shown them either, nor any
title or id. This may be revisited, if testing shows worse listings picked without them. One local command does
print description text: `scout data show-doc`, which prints the document that was
embedded so it can be checked. The
amenity list is shown as the host spelled it. A scratch script outside the
repository, printing only totals, found the host's own first name in none of the
amenity lists of the 58,048 listings by hosts with at most three. Titles
do reach the model, in search results and `get_listing`, as they reach the
terminal.

### Coordinates

`latitude` and `longitude` are **already offset by Inside Airbnb** — up to ~150m —
specifically so listings cannot be pinpointed. Scout uses them for coarse
bounding-box filtering only. Do not present them as a real address, and do not
add a feature whose value depends on them being exact.

## 5. What Scout stores

See `docs/ARCHITECTURE.md` § Schema for the full table definitions. In summary:

- **`listings`** — the searchable unit: text, typed attributes, amenity booleans,
  the embedded `doc_text`, and the vector. Two columns carry a caveat the load
  found in the file rather than in the data dictionary: **`price_gbp` is in
  pounds**, the currency London's snapshot quotes despite printing a dollar
  sign, and **`instant_bookable` is NULL for every row**, because the scrape has
  stopped publishing the field. NULL is the honest value — a NULL satisfies no
  comparison, so a filter on it returns nothing rather than something invented.
- **`reviews`** — `listing_id`, `date`, `comments`. Capped at
  `SCOUT_MAX_REVIEWS_PER_LISTING` (default 5, most recent). **No reviewer name,
  no reviewer ID.**
- **Lookup tables** — neighbourhoods, room types, property types, amenities.
- **`runs` and `run_steps`** (not built yet; see § 6) — what each query did: the
  query text, the mode, the tools called, truncated input and output summaries, timings, tokens, and cost.
  A step summary can quote listing and review text, so **the scrubber runs before
  a summary is written**, not before it is displayed. The same records are written
  as one JSONL file per run under `SCOUT_TRACE_DIR`, which is gitignored — a
  trace is a local artifact and is never committed.
- **No secrets in the stored settings snapshot.** The run record keeps the
  configuration so a report can be reproduced; the API key is to be excluded, and
  a test is to assert it once the run store exists (see § 6).

### Data that leaves the machine

Two paths, both deliberate:

1. **The Anthropic API.** The query, the grounding block, tool definitions, and
   tool results — which include listing fields and scrubbed review excerpts — are
   sent to Claude. That is inherent to the product.
2. **What a person pastes into a public issue or PR.** The bug-report template
   asks for `scout ask --json`, and the PR template for verification output.
   Both ask for it to be run with `--redact`, which leaves out listing names,
   listing ids and what the agent wrote after reading them (§ 4). What remains can still be matched against the public
   Inside Airbnb data. It is manual, and only ever sent by the person posting
   it.

**LangSmith receives nothing today.** LangGraph can send it a run's whole state by
itself, which would be listing titles, ids, coordinates and the agent's words, none
of them scrubbed. It does so whenever the environment has `LANGSMITH_TRACING=true`
(or one of that variable's older names) and a key, which somebody may have set for
another project. So `run_query`, the only place a graph is run, turns that off
whatever the environment says. It also deletes `LANGCHAIN_TRACING` and
`LANGCHAIN_HANDLER` from the process's environment for good, because LangChain refuses
to run with either set and tracing off. An optional export is planned. It will send only the
scrubbed, truncated summaries the run store holds, and only if `LANGSMITH_API_KEY`
is set for Scout.

Nothing else sends data anywhere. Loading the embedding model can contact the
Hugging Face Hub to fetch it or to check for a newer copy, and that request carries
no query and no listing. Scout does not fetch from Inside Airbnb at runtime, and it
has no telemetry.

## 6. Enforcement

Both constraints above fail *silently*. A stray `host_name` column returns
perfectly correct rows; a committed CSV passes every other test in the suite. So
the rules are checked rather than trusted — and this section says which checks
exist **at this commit**, because an enforcement claim nothing asserts is worse
than no claim at all.

### Enforced now

`tests/unit/test_privacy_audit.py` is the audit, and it is a unit test on
purpose: it reads text rather than a database, so it runs in well under a second
with no Postgres, alongside the schema-level check below, which needs one.

- No column whose name matches the dropped-fields list exists in any Scout
  table. Asserted twice: against `information_schema` once the migrations have
  been applied (`tests/integration/test_schema.py`), and against the migration
  files themselves without a database.
- No `reviewer_*` column exists at all, whatever it is suffixed with.
- No dropped-field name appears in any string literal under `src/`, except
  docstrings and the one list that names them in order to refuse them — so SQL that selects or
  copies a personal column fails here rather than at the first `COPY`.
- The columns the loader writes contain no personal field, and
  `ListingRow`/`ReviewRow` have no field one could sit in: the parsers' own
  tests assert that, which is the load-bearing check, because a field that does
  not exist cannot be written.
- The dropped-fields table in § 4 and the list the code enforces name exactly
  the same columns, so the prose and the code cannot drift apart.
- Each of those scans is pointed at a planted violation and asserted to fire. A
  scanner that cannot fail still reads like coverage.
- `data/`, `eval/labels/` and `SCOUT_TRACE_DIR` are ignored by git — asked of
  git itself, not of a reimplementation of its rules — nothing under them is
  tracked, and no tracked file is corpus-shaped.
- `scout eval label` shows a person judging relevance no description, no
  coordinates, no Airbnb id and no unscrubbed review
  (`tests/integration/test_evaluation.py`). It does show the listing's title and
  Scout's own id, and it has no `--redact`, so its output is never posted.
- The label files it writes do hold Airbnb ids. They go in a directory of their
  own, which carries its own `.gitignore`, no tracked file may be one, and the
  error for a damaged one never quotes it (`tests/unit/test_eval_labels.py`,
  `tests/unit/test_privacy_audit.py`).
- The PR template keeps its privacy checkbox, which names listing titles and
  listing ids and points at `--redact`. The bug-report template keeps its box
  asking reporters not to paste personal data, which names the same two and asks
  whether they ran `--redact`, and asks for `--redact` in its note, its trace
  field and its log field. `redact_for_posting` is attacked with output shaped
  like the future -- a tool call carrying a listing id, a listing description,
  an answer quoting a title, values of unexpected shapes -- and none of it may
  come through. The key paths a fully populated document loses must be exactly
  the deliberate removals, so a key added anywhere fails until someone
  classifies it, rather than quietly vanishing from what is posted. The redacted
  trace is checked against the same run. Every handled failure of `scout ask` is
  run under `--redact` with a host's name planted in the error, and so are
  unexpected ones raised while reading the settings, rendering the trace,
  building the JSON and redacting it. None of it may reach stderr, and neither
  may a log line, a warning, or the text of an exception in a background thread
  or one Python ignored (`tests/unit/test_cli_ask.py`).
- **No run is uploaded by the graph library.** With each variable that asks for it
  set, and a client that records what it is given, a run in either mode uploads
  nothing. The same graph run without the guard uploads the titles, ids and
  coordinates, so the test would notice the guard going. Nothing but `run_query`
  runs a graph (`tests/unit/test_privacy_audit.py`).
- **The name scrubber removes names from real-shaped review text** before it
  is embedded (`tests/unit/test_scrubber.py`), a name written into a review
  never reaches a stored document (`tests/unit/test_privacy_audit.py` and
  `tests/integration/test_load.py`), and there is exactly one scrubber in the
  package. Its measured error rates are in § 4. **The display half holds too:**
  a name written into a stored review never reaches what `get_reviews` hands
  the model or what `fetch_evidence` hands an answer, and only
  `review_display_text` calls the scrubber, so display and embedding scrub alike
  (`tests/unit/test_privacy_audit.py`,
  `tests/integration/test_tools.py`). `get_listing` shows no description
  (`tests/unit/test_tool_results.py`).

### Not enforced yet

Each of these needs the thing it would test, and none of them exists yet.

- **No personal name reaches the run store**, and **no API key appears in a
  run's stored settings snapshot**. The run store owns both; there is no
  `runs` table and no stored snapshot to assert against today.

If you find personal data stored anywhere in Scout, that is a **bug with priority
over feature work**, not a cleanup task.
