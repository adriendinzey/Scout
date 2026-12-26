# Scout

[![CI](https://github.com/adriendinzey/Scout/actions/workflows/ci.yml/badge.svg)](https://github.com/adriendinzey/Scout/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Ask for a place to stay in plain English, and an AI agent works out how to search for it.**

Scout turns a request into filters, then lets Claude choose its own next step over 92,633 real London rental listings: count the matches, check what prices look like, search, drop a filter, search again. The model decides what to do. The code decides what it is allowed to do.

Python 3.12 · LangGraph · Claude · PostgreSQL · vector search with [Brindle](https://github.com/adriendinzey/Brindle) and pgvector

> **Where it stands, 26 December 2026.** The agent runs end to end on real data and finishes with a list of listings. It does not write a recommendation yet. **How good its results are has not been measured:** it has run twice on the real model. Built with AI assistance (Claude Code). [Everything that works, and the test or run behind it](docs/STATUS.md).

## What a run looks like

A real run, shortened. The listings themselves are left out, because this repository holds no listing data.

```
Query:       3-bed in Hackney under £60 a night, 5-star, good for working remotely
Parsed:      neighbourhoods=[Hackney], max_price=£60, min_bedrooms=3, min_rating=5

 #  Tool             Filters, compared with the request               Came back                 Took
 1  count_matches    as asked                                         1 match                 244 ms
 2  count_matches    without min_rating                               8 matches                43 ms
 3  search_listings  as asked                                         1 listing               869 ms
 4  search_listings  without min_rating                               8 listings (limit)      221 ms
 5  count_matches    plus amenities [Dedicated workspace], without    3 matches                41 ms
                     min_rating

Stopped:     the agent decided it was done (finished)
Not met:     min_rating=5. The search loosened these, so some listings here may not meet them
Took:        9.7 s: parse 1.7 s, 5 tool calls 1.4 s (2 of them searches), and the rest waiting for
             the agent to choose
Cost:        $0.00296 for 5 model calls: 1 to parse ($0.00073), 4 by the agent ($0.00223)
```

**What it did well.** Only one listing meets this request, and eight do without the rating. The agent counted both before it searched, then dropped only the rating.

**What it did badly.** Seven of the eight results are private rooms for one guest, which is probably not what "3-bed" meant, and it did not say so. The day before, on the same request, its summary was wrong in three ways. [Both runs in full, with what changed between them](docs/FIRST_RUNS.md).

## How it works

1. **Parse.** Claude turns the request into filters and a phrase to rank by. Names are checked against the database, and an invented one never reaches SQL.
2. **Search.** Claude picks tools one at a time until it has enough or a limit stops it.
3. **Report.** Code, not the model, writes down every step, why the run stopped, what it cost, and which of your filters the results may not meet.

This is the search step, drawn by hand:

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

A limit that lives only in the prompt is a suggestion. Each of these has a test that fails if the limit is removed.

| Limit | What happens |
|---|---|
| 10 tool calls and 4 searches | The first call past either one ends the run |
| $0.10 a query | Priced from the tokens the API reports, and checked before every model turn and tool call. The turn that crosses it is still paid for |
| 60 seconds | No step starts after the clock runs out, though one already under way can finish late |
| Group size | A search for fewer guests than you asked for is refused |
| Repeats | The same call twice returns the first result |

[How each one works, and where it falls short](docs/ARCHITECTURE.md#the-limits).

## Decisions worth a look

- **The agent loop is written out by hand**, with no prebuilt agent helper anywhere, so its control flow can be read and tested. [`agent.py`](src/scout/graph/agent.py), [`limits.py`](src/scout/graph/limits.py)
- **It has a rival.** `--mode fixed` answers the same request with hardcoded rules, the same tools and no model after parsing. If it turns out as good for less money, this page will say so. [What the two share, and what they do not](docs/STATUS.md#the-baseline---mode-fixed)
- **A failure is never an empty result.** If the database breaks, the run stops with an error. Otherwise an agent would read "no results" and loosen filters to fix a broken connection.
- **The vector index misses matches when few exist, and Scout checks for that.** For one strict filter it found 4 of 8 on average, and for another usually none of 1. A search that comes back short now reads every listing, which took about 60 ms and found all 8. In the run above, the index alone missed the one listing that fits. [The details](docs/ARCHITECTURE.md#4-retrieval)
- **Personal data is dropped as the files are read.** Host and reviewer names and ids are never stored. Review text is stored as written, and a filter removes names before it is embedded, shown or sent to Claude. That is best effort: it catches 96.5% of mentions of the host's name, and about one word in five that it removes is not a name. [How that was measured](docs/DATA.md)
- **Nothing is spent by default.** Until you choose the real model, Scout uses a scripted fake, and CI has no API key.

Over 2,500 tests run on every push, against a real PostgreSQL database where it matters, with `mypy --strict` and `ruff` clean.

## Measured so far

These are recorded runs on one machine, on the London snapshot of 19 June 2026. They describe speed and cost, not quality.

| | |
|---|---|
| Loaded and searchable | 92,633 listings, with 291,004 reviews to read |
| Index search, connection already warm | 4.3 ms median, 10.6 ms p95 (200 searches) |
| Index search, first on a connection | 156 ms median, 210 ms p95 (40 searches) |
| One agent query | $0.0030 and $0.0033, in 10 and 13 s (two runs) |
| One `--mode fixed` query | $0.0002 in 2 s (one run, with its prompt already cached) |
| Startup before any query | 5 to 7 s, to load the embedding model |
| Turning requests into filters | Every filter right on all 21 recorded requests, 8 of them never used to adjust the prompt. Two miss on the words to rank by. They use a small made-up vocabulary, not London's |

**Not measured yet:** whether the results are good, whether the agent beats the hardcoded rules, and whether Brindle beats pgvector. The evaluation is built to answer all three, and losses will be published beside wins. So far there are 75 test queries, which Claude drafted and no person has reviewed as a whole, and I have judged 48 listings for 5 of them. [How it will work](docs/EVALUATION.md).

## Try it

**You need** Docker, [uv](https://docs.astral.sh/uv/), about 10 GB of disk (most of it PyTorch), and Claude API credits for the last step. The database container may use up to 4 GB of memory. Scout does not ship the data, so [download two files from Inside Airbnb](docs/DATA.md#1-getting-the-data) first.

```bash
docker compose up -d --wait      # PostgreSQL with Brindle and pgvector. The first build takes minutes
uv sync --all-extras
cp .env.example .env             # Then set SCOUT_SNAPSHOT_DATE, and ANTHROPIC_API_KEY to run queries

uv run scout doctor              # Checks the database and settings
uv run scout data migrate        # Creates the tables
uv run scout data load           # Reads the two files
uv run scout data embed          # About 30 minutes on 8 CPU cores. Safe to interrupt and resume
uv run scout data index          # About 6 minutes

# This one costs money: about a third of a cent, and it stops at 10 cents
SCOUT_LLM_BACKEND=anthropic uv run scout ask "quiet place near the water for two, under £200, good for working remotely"
```

Add `--mode fixed` for the hardcoded rules, `--json` for output a program can read, or `--redact` before posting a run in public.

[Every step explained](docs/GETTING_STARTED.md) · [What it costs, in detail](docs/COSTS.md) · [Developing Scout](docs/DEVELOPMENT.md)

## What it cannot do

- **Check availability.** It has no calendar, so "free in June" is reported as something it cannot filter on.
- **Measure distance.** Listing locations are approximate and Scout has no map. "Near the water" only affects ranking.
- **Search inside reviews.** A few recent review excerpts shape how a listing ranks, but the search is over listings. Something only one guest mentioned may be missed.
- **Include listings with gaps.** A new listing with no rating is left out when you ask for a rating. The run says when a filter did this.
- **Remove every name.** Names in lower case, and in scripts without capital letters, get through. A host's name in their own listing title is shown as written.
- **Speak for other cities.** It has one city and one snapshot.

[All the known limits, in more detail](docs/STATUS.md#limitations).

## Why it exists

[Brindle](https://github.com/adriendinzey/Brindle) is a PostgreSQL extension I also built with AI; its README calls it "fully vibe-coded". It applies filters inside the vector index, instead of before or after searching it. Scout tests that idea on real listings and real filters. The comparison with pgvector has not been run yet.

## More

| | |
|---|---|
| [Status](docs/STATUS.md) | Every component, with the test or recorded run behind it |
| [Architecture](docs/ARCHITECTURE.md) | How it is built, and why |
| [Evaluation](docs/EVALUATION.md) | How quality will be measured |
| [Data and privacy](docs/DATA.md) | Where the data comes from, and what is thrown away |
| [Roadmap](docs/ROADMAP.md) | What is next |

Listing and review data comes from [Inside Airbnb](http://insideairbnb.com), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Scout is not affiliated with it, and no Inside Airbnb data is in this repository ([NOTICE](NOTICE)). Scout's own code is [MIT licensed](LICENSE).
