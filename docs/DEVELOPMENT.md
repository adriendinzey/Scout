# Scout — Development

## 1. Where the working tree lives

**Work in WSL2 on the Linux-native filesystem** — `~/code/scout`, not under
`/mnt/c` or `/mnt/d`.

Two reasons, both of which bite hard:

- **Docker.** The Compose Postgres runs in WSL. A bind mount reaching a Windows
  drive goes over the 9P protocol and is dramatically slower, and the `initdb`
  scripts need Unix permissions and LF line endings.
- **Python.** `uv sync` writes thousands of small files into `.venv`. On `/mnt/*`
  that is minutes instead of seconds.

`.gitattributes` forces LF in the repo, which keeps the shell scripts and
`initdb` SQL working regardless of what checks them out.

## 2. First-time setup

```bash
# Toolchain
curl -LsSf https://astral.sh/uv/install.sh | sh    # uv (Python + venv manager)
# Docker: use Docker Desktop with the WSL2 backend, or docker-ce inside WSL.

git clone https://github.com/adriendinzey/scout.git ~/code/scout
cd ~/code/scout

uv sync --all-extras       # --all-extras pulls torch for the embedder (~2 GB)
cp .env.example .env       # then add your ANTHROPIC_API_KEY

docker compose up -d --wait   # first build compiles Brindle; takes a few minutes
uv run scout doctor           # confirms Postgres + both extensions
```

`--all-extras` is needed for `scout data embed`, `scout eval label`, `scout ask`,
`scripts/measure_index.py`, `scripts/answer_check.py` and `scripts/whole_runs.py`, which
all load the embedding model. For everything else `uv sync` is enough and much faster — which is why CI does not
use it.

## 3. The daily loop

```bash
uv run ruff check . && uv run ruff format --check .
uv run mypy                              # strict, on src/
uv run pytest -m "not integration"       # fast; no database needed
uv run pytest                            # everything; needs the database up
uv run scout ask "..."                   # the actual product
```

Green on all four is the bar for opening a PR. CI runs exactly these.

## 4. The database image

`docker/Dockerfile` builds one Postgres 17 image carrying **both** extensions:

- **Brindle**, compiled with `cargo-pgrx` from a **pinned commit** (`BRINDLE_REF`).
- **pgvector**, the evaluation baseline, pinned by tag.

They share one database on purpose: comparing retrieval methods across different
copies of the data would prove nothing.

The running container records which Brindle it carries:

```bash
docker compose exec db cat /etc/brindle-commit.txt
```

### Bumping Brindle

`BRINDLE_REF` is a deliberate decision, not a chore — Dependabot is configured
not to touch it. Changing it invalidates every published number, so it comes with
an eval re-run and an update of the README and `docs/STATUS.md`. If Scout needs something Brindle cannot do,
**open an issue on Brindle** rather than working around it here; this repo never
modifies Brindle.

## 5. Memory: the constraint that surprises people

Brindle decodes its own copy of the index **per backend connection**, and keeps
it only if it fits `brindle.cache_max_mb` (default 256 MB). Measured on the
London index, 92,633 listings with 384-dimension vectors and 29 filter columns:

| | Total | Per listing |
|---|---|---|
| Private memory of a connection that has searched | **198 MiB** (3.1 MiB before its first search) | 2,201 bytes |
| Size Brindle counts against `brindle.cache_max_mb` | **204 MiB of 256** | about 2,310 bytes |

**The index fits, using 80% of the cap, and stops fitting at about 116,000
listings.** Past that, nothing is cached and every search decodes the whole index
again. Measured with the cache turned off, that is 143 ms per search instead of
4.3 ms.

The two sizes differ because Brindle counts the memory it reserved and the kernel
counts the memory it used. The first decides whether the copy is kept, and the
second is what a connection costs the machine.

**So pool size is a memory multiplier, not just a concurrency knob:**

| `SCOUT_DB_POOL_SIZE` | Decoded indexes in memory |
|---|---|
| 1 | 198 MiB |
| **4 (default)** | **790 MiB** |
| 8 | 1.5 GiB |

**Keep it at 4, and do not go above 5 without raising the container's memory
limit.** `docker-compose.yml` gives the database 4 GB. `shared_buffers` takes 1 GB
of it, and 2 GB is set aside for an index rebuild, which can run while searches go
on. That 2 GB is `maintenance_work_mem`, an allowance rather than a measurement:
pgvector's build stays within it, and Brindle's does not read it. The 1 GB left
holds 5 connections at 198 MiB. Past the limit the kernel kills a server process,
and PostgreSQL then restarts every connection.

A larger default would buy nothing yet either. Nothing in Scout runs more than one
search at a time, and the pool opens a second connection only when two overlap.

### Why this is more than was predicted

This section used to predict 1.9 KB per listing, 172 MB for London, by scaling
Brindle's own figure of 887 bytes per node at 128 dimensions. That was wrong in
two directions:

- **It left out the filter columns,** which is the larger error. Brindle decodes
  every filter column of every listing, at 16 bytes each.
- **It was a little high for the rest.** Brindle's 887 counts the memory it
  reserved, and the figures here count the memory it used.

A separate experiment shows both, on two synthetic indexes over 20,000 random
384-dimension vectors. It was run once, `measure_index.py` does not repeat it, and
its output is not kept:

| Key columns | Private memory per listing |
|---|---|
| The vector only | 1,735 bytes |
| The vector and 29 filter columns | 2,214 bytes |

So a filter column costs about 1.5 MB per connection on London, whether or not
a query uses it.

### Measuring it again

```bash
uv sync --extra embed
uv run python scripts/measure_index.py
```

It only reads, takes about a minute, and writes the run with its full manifest to
`eval/runs/`. It refuses to record timings while other work uses more than half a
core, so close other sessions first.

- **Cold and warm latency are always reported separately.** A new connection pays
  for one decode, and quoting only warm numbers would flatter Scout. Each sample
  records how many index pages it read: a decode reads all of them and a warm
  search reads one, so neither kind can be filed under the other.
- **Private memory is `RssAnon` plus `VmSwap`** from the backend's
  `/proc/self/status`. Total RSS would also count the shared buffers the decode
  read through, which exist once for the server. `pg_backend_memory_contexts`
  reports about 2 MiB for the same connection, because Brindle's cache is not in
  PostgreSQL's allocator.

### What a search costs

| London, `ef_search` 100, 100 rows asked for | p50 | p95 | Range | Searches |
|---|---|---|---|---|
| **Cold:** the first search on a new connection | 156 ms | 210 ms | 149–241 ms | 40 |
| **Warm:** later searches on the same connection | 4.3 ms | 10.6 ms | 3.8–13.6 ms | 200 |
| Cache off: a decode on every search | 143 ms | 172 ms | 134–180 ms | 40 |

Five fixed queries, each under four filter sets, timed at the client from sending
the statement to its last row. Embedding the query is not included. "Cold" is a new
connection to a running server that already holds the index in shared buffers. A
server that has just started also has to read it from disk, which is not measured
here.

Warm latency depends on how selective the filter is:

| Filter | Listings that match | Returned | Warm p50 | Warm p95 |
|---|---|---|---|---|
| None | 92,633 | 100 | 4.0 ms | 4.4 ms |
| Up to £200, sleeps 2 | 28,185 | 100 | 4.1 ms | 4.5 ms |
| Westminster, up to £200, sleeps 2 | 1,983 | 100 | 4.3 ms | 10.5 ms |
| Westminster, up to £150, sleeps 4, rated 4.8+, workspace | 22 | 6–15 | 10.2 ms | 12.1 ms |

The last row is slower and also incomplete. Fewer listings match than the 100 asked
for, and the index does not find all of them. That is a recall question, which the
evaluation will measure (`docs/EVALUATION.md` § 3). These are the index's own figures: a
search that falls short now goes on to check every listing (`docs/ARCHITECTURE.md` § 4).

**The run.** London 2026-06-19, 92,633 listings, 2026-12-25 19:11 UTC, on an Intel
Core i7-9700K CPU @ 3.60GHz (8 cores, 15.6 GiB) under WSL2, with PostgreSQL 17.11,
Brindle `025b1315`, pgvector 0.8.0, `shared_buffers` 1 GB and the container limited
to 4 GB. Other work on the machine used up to 0.19 cores between the timed phases
and at least 0.33 during them; load on the Windows host outside WSL is not visible
to it. The index itself built in 325 seconds (325–359 over the 5 builds with its
column order; one earlier build had the same columns in another order) and takes
183.7 MiB on disk. The pgvector baseline took 42 seconds (41–46 over 6) and
180.8 MiB.

## 6. Parallel development with git worktrees

Several agents or sessions must **never share one working directory** — they will
stomp on each other's uncommitted files, and two branches cannot be checked out in
one directory anyway.

```bash
scripts/worktree.sh new T-021-filter-sql   # own branch, dir, venv, and Postgres
cd ../scout-wt/T-021-filter-sql
uv sync
scripts/db.sh up
scripts/worktree.sh ls                     # what's active, and on which port
scripts/worktree.sh rm T-021-filter-sql    # after the PR merges
```

Each sandbox gets:

| Isolated | How |
|---|---|
| Directory + branch | `git worktree` |
| Python environment | `uv` creates a `.venv` per directory automatically |
| Postgres + its data | its own Compose **project name** and a free host port |
| Scout's config | a generated `.env` pointing at that port, with `SCOUT_LLM_BACKEND=fake` |

That last one matters: a parallel task defaults to the fake LLM backend, so
running five sandboxes at once cannot quietly run up an API bill.

Run database commands through `scripts/db.sh`, which sources the sandbox's
settings. Plain `uv run ...` needs no wrapper.

> If you drive sub-agents via the Claude Code Agent tool, `isolation: "worktree"`
> sets the worktree up for you — but the database isolation still comes from
> `scripts/worktree.sh` / `scripts/db.sh`.

## 7. Working offline, and not spending money

`SCOUT_LLM_BACKEND=fake` runs the whole graph against deterministic canned
responses. It is the default, so an unconfigured checkout cannot call a paid API
by accident, and **no test calls the real Anthropic API** — in CI or locally.

Switch to `anthropic` deliberately, for runs whose output you intend to publish.
`SCOUT_MAX_RUN_COST_USD` refuses to start a run whose projected spend exceeds it.

### Recording the Parse regression answers

`tests/unit/test_parse_regression.py` replays real Claude answers to the queries
in `tests/fixtures/parse/cases.json` through the Parse node, with the backend
faked, and checks each against an expectation written before its first
answer was recorded. Each recording keeps the request it answered, exactly as it
went out, and the test refuses to replay it against any other. So when you change
the Parse prompt, the grounding block, the response schema, the effort level,
the output budget or the default parse model, that test fails with a diff of
what changed, and the answers have to be recorded again:

```bash
SCOUT_LLM_BACKEND=anthropic uv run python scripts/record_parse_fixtures.py
```

It needs `ANTHROPIC_API_KEY` (environment or `.env`), and refuses to run on the
fake backend or on any parse model but the default, whose answers are the only
ones the test accepts. A run is about two dozen calls: it refuses to start if the
worst case would pass `SCOUT_MAX_RUN_COST_USD`, and prints what it actually
spent. It sends one query as a canary and stops there if the API refuses it,
sends the same request again and prints both calls' cache writes and reads,
then parses every query and says which answers differ from their expectation.
`tests/fixtures/parse/recorded/` is replaced only once every query has an answer,
as one directory. A run that stops early leaves it unchanged, keeps the answers
it already paid for in a staging directory, and prints where that is. A wrong
answer is still written, because it is a finding, and it fails the test until
the prompt is fixed or the answer is entered in `KNOWN_MISSES` in the test with
what is wrong. A known miss runs as a strict xfail: it shows in every run, and
fails again once the answer comes out right.
Never edit a recording by hand, and never re-run the script to get a passing
answer. Commit the refreshed recordings with the change that made them stale,
and put the script's output in the PR.

### Checking what the answer model writes

No test can say whether the answer's prompt works on the real model. After changing that
prompt, the documents it is sent, the effort level or the answer model, ask for a few
answers and read them:

```bash
uv run python scripts/answer_check.py data/whole-runs/<time>/03.json
```

That calls nothing. It runs the searches, writes the exact request each answer would send,
and says what sending it would cost. With `SCOUT_LLM_BACKEND=anthropic` and `--send` it
makes one call for each request, up to `--max-calls` (5) and `--max-usd` (0.02), both
checked before every call. It takes files that `scout ask --json` printed. Nothing is
parsed again, and their searches are run again. `--thinking off` and `--thinking low` write a
batch's answers another way, to compare on the same runs. **Never give it a run of an eval query.**
That set is not for tuning, and four of its queries were used for it once
([EVALUATION.md](EVALUATION.md) § 2).

It prints how many reasons and pieces of evidence were thrown away, and why. For each
answer it writes the request, the whole response, the tokens and the cost, and a page with
the answer beside everything the model read. The files hold listing titles and reviews, so
they go under `data/`, which git ignores, and the script refuses any other place in the
repository.

To see whole runs, from the request to the printed answer:

```bash
uv run python -m scripts.whole_runs
```

That goes through the ten requests in `scripts/whole_runs.txt` with a stand-in for the
model, and calls nothing. `--requests` takes another file: write new ones once a batch's
answers have changed something. With `SCOUT_LLM_BACKEND=anthropic` and `--send`, each is asked
once, up to `--max-runs` (10) and `--max-usd` (0.08). Both are checked before every run,
counting the most the next one could cost. It keeps each run as `scout ask` and `scout ask
--json` print it, with and without `--redact`, under `data/`.

## 8. Branch protection

`main` is protected: changes land only via PR, required checks must pass, the
branch must be up to date, history stays linear (rebase, not merge), and
force-pushes and deletion are blocked. The maintainer merges.
