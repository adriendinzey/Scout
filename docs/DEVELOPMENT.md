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

uv sync --all-extras       # --all-extras pulls torch for the embedder: 5.8 GB installed
cp .env.example .env       # then add your ANTHROPIC_API_KEY

docker compose up -d --wait   # the first time, builds the image in about a minute
uv run scout doctor           # confirms Postgres + both extensions
```

`--all-extras` is needed for `scout data embed`, `scout eval label`, `scout eval retrieval`,
`scout ask`, `scripts/answer_check.py` and `scripts/whole_runs.py`,
which all load the embedding model. For everything else `uv sync` is enough and much faster — which is why CI does not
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

- **Brindle**, its published package for one release, refused unless its SHA-256 is the one
  written in the Dockerfile.
- **pgvector**, the evaluation baseline, pinned by tag and compiled for any x86-64 processor.

**The image is for x86-64 only,** because Brindle's package is. On another processor the build
stops and says so. Compiling Brindle instead is not offered: it needs a Rust toolchain and more than
3 GB of memory, and nobody has tried it here on another processor.

They share one database on purpose: comparing retrieval methods across different
copies of the data would prove nothing.

The running container records which Brindle it carries:

```bash
docker compose exec db cat /etc/brindle-commit.txt
```

### Bumping Brindle or pgvector

Both are deliberate decisions, not chores — Dependabot is configured not to touch them. They move
together, because a new version of one against an old version of the other would be an unfair
comparison. Changing them invalidates every published number, so it comes with an eval re-run and
an update of the README and `docs/STATUS.md`. For Brindle that is three lines of the Dockerfile,
the version, its commit and its checksum, and the image's name in `docker-compose.yml`. If Scout
needs something Brindle cannot do, **open an issue on Brindle** rather than working around it here;
this repo never modifies Brindle.

### A database set up before 0.5.0

If you loaded listings while Scout ran Brindle 0.0.1, `scout doctor`, `scout data index` and every command
that searches refuse to use that database, whether its old server is still running or the new image
was started on it. Move it across. It takes seconds. **Nothing is
embedded again.** Stop anything that uses the database first.

```bash
git pull
scripts/db_copy.sh keep                 # stops the server, and keeps a copy of its volume to go back to
docker compose up -d --wait             # builds the new image, about a minute, and starts it on your data
docker compose exec -T db psql -U scout -d scout < scripts/upgrade_extensions.sql
```

- **The copy** needs as much disk as the database. It is compared with the original, byte for byte, and
  then sealed with a checksum of all of it. Without the seal it is never used. The script ends by naming the
  volume it made.
- **The move** is one transaction. It takes the embeddings out of Brindle's old type and puts them into the
  new one, because Brindle has no update from 0.0.1, and it updates pgvector. It commits only if every
  embedding and every document is what it was. If you interrupt it, run it again: it may have finished in the
  server all the same, and it says so. It drops both vector indexes. A search needs neither, and `scout data index` builds
  them again in a few minutes.
- **To go back,** until you remove the copy. It needs the image you ran before,
  `scout-postgres:17-brindle`, so keep that too.

  ```bash
  scripts/db_copy.sh restore            # checks the copy, and only then replaces what is there
  git switch --detach a3975d1           # the last commit before the move
  docker compose up -d --wait
  ```

- **When `scout doctor` is content and a search works,** remove the copy: `docker volume rm` with the name the
  script gave, such as `scout_pgdata_before`.

**From a later version than 0.0.1** the script is not needed, and refuses. `ALTER EXTENSION brindle UPDATE;` and
`ALTER EXTENSION vector UPDATE;` do it, and the release notes say whether to build the indexes again. A
database newer than its server needs the newer image.

A database with nothing in it worth keeping can go instead: `docker compose down -v`, and set it up again.

## 5. Memory and connections

**A connection is cheap.** Both vector indexes are read through PostgreSQL's shared buffers, which
exist once for the server. On 92,633 made-up listings, a connection that had searched held about 4 MiB
of its own, against 3 before. Brindle 0.0.1 kept a copy of its whole index for each connection, 198 MiB
for London, so older notes about Scout warn against a larger pool. That is over.

`SCOUT_DB_POOL_SIZE` is the most searches at once, 4 by default. Nothing in
Scout runs more than one at a time yet, and the pool opens a second connection only when two overlap. PostgreSQL may
put up to three processes on one search.

**What the database container does need memory for.** `docker-compose.yml` gives it 4 GB:
`shared_buffers` takes 1 GB, and an index build is allowed 2 GB (`maintenance_work_mem`). pgvector's build
stays within that, and Brindle's does not read it. Past the container's limit the kernel kills a
server process, and PostgreSQL then restarts every connection.

**What a search costs** is measured by `scout eval retrieval`, which times every method warm and on a
new connection, and weighs the connections. [On the London listings](RETRIEVAL_RESULTS.md)
reading every listing that matches, as a search does, took 38 ms at the median and 169 at p95 once a connection was
warm, and 45 ms at the median on a new one. Brindle's index took 14 ms, and 22 on a new one.

**With Brindle's index, expect a filtered search to be slower than it was with 0.0.1 on a used connection.** On 92,633 made-up listings, 0.5.0 found
as much as 0.0.1 or more for each of ten filters. The London listings did not repeat that where few match: on ten
such searches it found 71%, and 0.0.1 had found 84%, which is too few searches to be sure of. Where most listings match it took 1.1 to 1.2 times as long, for
one neighbourhood 2.7 times, and for the strictest filters 5 times. Another made-up set gave 1.2 to 2.5 times, so how
much depends on the listings. 0.0.1 walked a copy of the index in the connection's own memory.
0.5.0 reads pages from the shared buffers, and looks further. It keeps the filter values beside each link
of the graph only up to 13 columns, and this index has 29, so it reads a page for each listing it tests.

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
parsed again, and their searches are run again. **Never give it a run of an eval query.**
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
