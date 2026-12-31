# Scout

[![CI](https://github.com/adriendinzey/Scout/actions/workflows/ci.yml/badge.svg)](https://github.com/adriendinzey/Scout/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Ask for a place to stay in plain English, and an AI agent works out how to search for it.**

Scout turns a request into filters, then lets Claude choose its own next step over 92,633 real London rental listings: count the matches, check what prices look like, search, drop a filter, search again. The model decides what to do. The code decides what it is allowed to do.

Python 3.12 · LangGraph · Claude · PostgreSQL · vector search with [Brindle](https://github.com/adriendinzey/Brindle) and pgvector

> **Where it stands, 30 December 2026.** The agent runs end to end on real data and finishes with a written answer. **How good its results and answers are has not been measured.** In its first ten real runs that ended in an answer, at least 5 of 24 reasons said something untrue of the listing, the request or a guest's words. After fixes, 2 of 15 did on five new requests, and 0 of 8 on three more after the answer changed again. That is too few to show an improvement. Claude checked them, and no person has. Built with AI assistance (Claude Code). [Everything that works, and the test or run behind it](docs/STATUS.md).

## What a run looks like

A real search from before answers were added, shortened: the listings, the agent's closing words, a last count, notes, time and cost are among what is left out. This repository holds no listing data.

```
Query:       3-bed in Hackney under £60 a night, 5-star, good for working remotely
Parsed:      neighbourhoods=[Hackney], max_price=£60, min_bedrooms=3, min_rating=5

 #  Tool             Filters, compared with the request               Came back                 Took
 1  count_matches    as asked                                         1 match                 244 ms
 2  count_matches    without min_rating                               8 matches                43 ms
 3  search_listings  as asked                                         1 listing               869 ms
 4  search_listings  without min_rating                               8 listings (limit)      221 ms

Not met:     min_rating=5. The search loosened these, so some listings here may not meet them
```

This request was made hard on purpose. Dropping a filter is not typical: in 15 later runs, the agent found listings that way once.

**What it did well.** Only one listing meets this request, and eight do without the rating. The agent counted both before it searched, then dropped only the rating.

**What it did badly.** Seven of the eight results are private rooms for one guest, probably not what "3-bed" meant, and it did not say so. The day before, its summary was wrong in three ways. Its instructions were then rewritten, and one better run does not prove those are gone. [This run's trace, and what changed since the one before](docs/FIRST_RUNS.md).

**A run now starts with its answer.** This one is made up, listings, guests and all. A test keeps it to what the code prints:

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
```

## How it works

1. **Parse.** Claude turns the request into filters and a phrase to rank by. Names are checked against the database, and an invented one never reaches SQL.
2. **Search.** Claude picks tools one at a time until it has enough or a limit stops it.
3. **Answer.** Claude recommends up to three, with a guest's words or a stored fact behind each reason. Code checks they are real, not that they support it. Code names what a listing gives up, if anything, and what could not be checked.
4. **Report.** Code, not the model, writes down every step, why the run stopped, what it cost, and which of your filters the results may not meet.

This is a sketch of the search step:

```mermaid
flowchart LR
    IN([from parse:<br/>filters + semantic query]) --> model{the model<br/>which tool next?}
    model -->|a tool call| limits{the code<br/>within the limits?}
    limits -->|yes| tools[search_listings · count_matches<br/>field_stats · get_listing · get_reviews]
    tools -->|the result| model
    model -->|done| OUT([listings, why it stopped,<br/>what may not be met])
    limits -->|no| OUT
```

### The limits are code

A limit that lives only in the prompt is a suggestion. Each of these has a test that fails if the limit is removed. They are the agent's. `--mode fixed` shares the clock and the group size, and has its own rule for when to stop.

| Limit | What happens |
|---|---|
| 10 tool calls and 4 searches | The first call past either one ends the search |
| $0.10 a query | Priced from the tokens the API reports, and checked before every model turn and tool call, and before the answer. The turn that crosses it is still paid for |
| 60 seconds | 40 to search and 20 to answer. No search or model call starts after its time runs out, though one already under way can finish late. Ranking and reading reviews for the answer always get up to 3 seconds |
| Group size | A search for fewer guests than you asked for is refused |
| Repeats | The same call twice returns the first result |

[How each one works, and where it falls short](docs/ARCHITECTURE.md#the-limits).

## Decisions worth a look

- **The agent loop is written out in full**, with no prebuilt agent helper anywhere, so its control flow can be read and tested. [`agent.py`](src/scout/graph/agent.py), [`limits.py`](src/scout/graph/limits.py)
- **It has a rival.** `--mode fixed` answers the same request with hardcoded rules and the same tools. It uses the model only to parse and, as the agent does, to write the answer. If it turns out as good for less money, this page will say so. [What the two share, and what they do not](docs/STATUS.md#the-baseline---mode-fixed)
- **A failure is never an empty result.** If the database breaks, the run stops with an error. Otherwise an agent would read "no results" and loosen filters to fix a broken connection.
- **The vector index misses matches when few exist, and Scout checks for that.** With the Brindle it ran first (0.0.1), one strict filter found 4 of 8 on average. A search that comes back short now reads every listing, unless time runs out first. That took about 60 ms and found all 8. The version it runs now still needs the check. [The details](docs/ARCHITECTURE.md#4-retrieval)
- **It says what answered each search.** PostgreSQL uses the vector index only where it expects that to be quicker, and reads every listing otherwise. The rows look the same, so Scout has PostgreSQL count what each search read, and records which it was. An answer is called complete only if the whole table was seen to be read.
- **The name and id columns are dropped as the files are read**, for hosts and reviewers alike. Names that people typed into reviews, titles and descriptions are still stored as written. A filter removes names from review text before it is embedded, shown or sent to Claude. That is best effort: it catches 96.5% of mentions of the host's name, and about one word in five that it removes is not a name. [How that was measured](docs/DATA.md)
- **Nothing is spent by default.** Until you choose the real model, `scout ask` refuses to run. Tests use a scripted fake, and CI has no API key.

Over 3,300 tests run on every pull request, against a real PostgreSQL database where it matters, with `mypy --strict` and `ruff` clean.

## Measured so far

All but the last row are recorded runs on one machine, on the London snapshot of 19 June 2026, before Scout moved to Brindle 0.5.0 and pgvector 1.0.0. They describe speed and cost, not whether the results are good.

| | |
|---|---|
| Loaded and searchable | 92,633 listings, with 291,004 reviews to read |
| First search of a real run | 228 to 1,743 ms in all, over 21 runs |
| One agent query, answer included | $0.0053 with nothing cached, then $0.0031 to $0.0040 for four straight after, in 19 to 23 s each. Three runs of the version after it took $0.0029 to $0.0038 and 21 to 26 s |
| One `--mode fixed` search, without an answer | $0.0002 in 2 s (one run, with its prompt already cached) |
| Startup before any query | 5 to 7 s, to load the embedding model |
| Turning requests into filters | Every filter right on all 21 recorded requests, in the fifth recording. The prompt was not corrected on 8 of them. Two miss on the words to rank by. They use a small made-up vocabulary, not London's |

### Does Brindle beat pgvector? It is a trade-off

Brindle is my own project, so what would count as a win was [written down before the run](docs/EVALUATION.md#retrieval). 71 searches, each for the ten nearest of the London listings, with Brindle `025b131` and pgvector 0.8.0:

| | Found of the true ten | Warm search, median and p95 | First search on a connection | Memory for each connection |
|---|---|---|---|---|
| **Brindle** | 89.3% | 4.4 and 16.5 ms | 157 ms | 197 MiB |
| **pgvector, iterative scan** | 88.3% | 4.2 and 47.2 ms | 9 ms | 4 MiB |
| pgvector, filtered afterwards | 60.8% | 3.4 and 4.3 ms | 7 ms | 4 MiB |
| No vector index, every match compared | 100% | 46 and 177 ms | 63 ms | 4 MiB |

- **Against pgvector's iterative scan,** what they find is too close to call. Brindle is faster on searches that very few listings match, where ordinary indexes on the filters beat both, and much slower on a connection's first search.
- **At this size, and with one search at a time, Scout does not need a vector index.** An ordinary PostgreSQL scan finds everything, and nobody would notice 46 ms beside the 20 seconds a model takes. What Scout runs, Brindle with a scan when it comes back short, found 91.5%.
- **Scout has moved to newer versions of both since.** Brindle 0.5.0 and pgvector 1.0.0 are measured next, [by the same rules](docs/EVALUATION.md#retrieval), and published whatever they show. The table says nothing about them.

[The whole result, and what it does not say](docs/RETRIEVAL_RESULTS.md).

**Not measured yet:** whether the results and answers are good, and whether the agent beats the hardcoded rules. The evaluation is planned to answer both, and losses will be published beside wins. Its queries and their labels exist so far. Claude drafted the 75 queries, and no person has reviewed them as a whole. I judged which listings suit 10 of them, and Claude judged 61 more. The other four match nothing. On seven of my ten it answered before seeing my answers, and matched them on 53 of 69 listings, where saying yes to every one would have matched 42. [How it will work, and how far to trust those labels](docs/EVALUATION.md#2-the-eval-set).

## Try it

**You need** an x86-64 processor, because Brindle's package is for no other, with Linux, macOS or WSL2, Docker, [uv](https://docs.astral.sh/uv/), and Claude API credits for the last step. The setup takes about 8.5 GB of disk, most of it PyTorch. The database container may use up to 4 GB of memory. Scout does not ship the data, so [download two files from Inside Airbnb](docs/DATA.md#1-getting-the-data) first.

```bash
git clone https://github.com/adriendinzey/Scout.git && cd Scout
docker compose up -d --wait      # PostgreSQL with Brindle and pgvector. The first build takes about a minute
uv sync --all-extras
mkdir -p data/london             # Put the two files here
cp .env.example .env             # Then set SCOUT_SNAPSHOT_DATE, the files' release date, and ANTHROPIC_API_KEY

uv run scout doctor              # Checks the database and settings
uv run scout data migrate        # Creates the tables
uv run scout data load           # Reads the two files
uv run scout data embed          # About 30 minutes on 8 CPU cores. Safe to interrupt and resume
uv run scout data index          # A few minutes

# This one costs money: about half a cent for a first query, less for others soon after. It stops at 10 cents
SCOUT_LLM_BACKEND=anthropic uv run scout ask "quiet place near the water for two, under £200, good for working remotely"
```

**Set Scout up before it moved to Brindle 0.5.0?** Your database [has to be moved across](docs/DEVELOPMENT.md#a-database-set-up-before-050), without embedding anything again.

Add `--mode fixed` for the hardcoded rules, `--json` for output a program can read, or `--redact` before posting a run in public.

[Every step explained](docs/GETTING_STARTED.md) · [What it costs, in detail](docs/COSTS.md) · [Developing Scout](docs/DEVELOPMENT.md)

## What it cannot do

- **Check availability.** It has no calendar. Asked for "free in June", the answer says it can't check that, if Claude reported it.
- **Know more about a stay than the data says.** A place whose data says it takes only shorter stays is not suggested. A host can say otherwise in words: one place suggested for two weeks takes three nights at most by its title and 365 by its data.
- **Measure distance.** Listing locations are approximate and Scout has no map. "Near the water" only affects ranking.
- **Search inside reviews.** A few recent review excerpts shape how a listing ranks, but the search is over listings. Something only one guest mentioned may be missed.
- **Include listings with gaps.** A new listing with no rating is left out when you ask for a rating. The run says when a filter did this.
- **Remove every name.** Names in lower case, and in scripts without capital letters, get through. A host's name in their own listing title is shown as written.
- **Speak for other cities.** It has one city and one snapshot. Another snapshot will give different numbers.

[All the known limits, in more detail](docs/STATUS.md#limitations).

## Why it exists

[Brindle](https://github.com/adriendinzey/Brindle) is a PostgreSQL extension I also built with AI; its README calls it "fully vibe-coded". It applies filters inside the vector index, instead of before or after searching it. Scout tests that idea on real listings and real filters. [So far it is a trade-off](docs/RETRIEVAL_RESULTS.md).

## More

| | |
|---|---|
| [Status](docs/STATUS.md) | Every component, with the test or recorded run behind it |
| [Architecture](docs/ARCHITECTURE.md) | How it is built, and why |
| [Evaluation](docs/EVALUATION.md) | How quality will be measured |
| [Data and privacy](docs/DATA.md) | Where the data comes from, and what is thrown away |
| [Roadmap](docs/ROADMAP.md) | What is next |

Listing and review data comes from [Inside Airbnb](http://insideairbnb.com), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Scout is not affiliated with it, and no Inside Airbnb data is in this repository ([NOTICE](NOTICE)). Scout's own code is [MIT licensed](LICENSE).
