# Scout — Getting started

Every step, with what it does. The short version is in the [README](../README.md), with
what you need first. Before step 5, set `SCOUT_SNAPSHOT_DATE` in `.env`. Before step 10,
set `ANTHROPIC_API_KEY`.

These steps work today:

```bash
# 1. Database: Postgres 17 with Brindle and pgvector, both pinned, in one image.
#    The first time, it is built in about a minute. For x86-64 processors only.
docker compose up -d --wait

# 2. Python environment. The extras pull in torch, which embedding (step 8) and
#    `scout ask` need. A plain `uv sync` does for the rest.
uv sync --all-extras
cp .env.example .env      # This ships SCOUT_LLM_BACKEND=fake and an empty key,
                          # so a fresh copy cannot spend money.

# 3. Check the database, the extensions, and the configuration.
uv run scout doctor

# 4. Create the schema.
uv run scout data migrate

# 5. Load the snapshot. See "Getting the data" below, because Scout does not
#    download it for you. SCOUT_SNAPSHOT_DATE is required, since listing ids
#    are not stable between releases. The two files go in data/london/, inside the clone.
uv run scout data load

# 6. Derive the indexed amenity booleans, and see how the amenity groups rank.
#    `scout data load` already derives them; this recomputes them on demand,
#    and with no flag it just prints the ranking.
uv run scout data amenities --report

# 7. Read the text Scout will embed for a listing. `scout data load` already
#    builds every document; `scout data docs` rebuilds them on demand.
uv run scout data show-doc 1

# 8. Embed every listing. Needs the extras from step 2. About 30 minutes on
#    8 CPU cores; interrupt it and run it again to resume. `scout ask` refuses to
#    run while a listing lacks an embedding, because every search would miss it.
uv run scout data embed

# 9. Run the tests. The integration tests need the database from step 1.
uv run pytest
```

Then search. `scout ask` needs the `embed` extra and the real model, so it refuses to run on the default fake backend. **Every query is paid for.** In agent mode it makes one call to Claude to parse the request (two if the first answer fails validation) up to 11 more as the agent searches, and one to write the answer. After parsing, no further call is made once it has cost $0.10. In fixed mode it makes only the first and the last:

```bash
# 10. Parse the query, let the agent search, and print an answer, every step and the
# listings found.
SCOUT_LLM_BACKEND=anthropic uv run scout ask "quiet place near the water for two, under £200, good for working remotely"

# The same request with hardcoded rules choosing the steps, or with one search and no more.
SCOUT_LLM_BACKEND=anthropic uv run scout ask "3-bed in Hackney under £60 a night, 5-star" --mode fixed
SCOUT_LLM_BACKEND=anthropic uv run scout ask "3-bed in Hackney under £60 a night, 5-star" --mode fixed --no-relax

# A run as JSON, in the shape documented in docs/ARCHITECTURE.md § 7.
SCOUT_LLM_BACKEND=anthropic uv run scout ask "somewhere near the water with a workspace" --json

# Before pasting either into a public issue or PR: no listing names or ids, and none of the
# agent's, the answer's or a guest's own words.
SCOUT_LLM_BACKEND=anthropic uv run scout ask "somewhere near the water with a workspace" --json --redact
```

A search reads every listing that matches, so it needs no index. `scout data index` builds two, Brindle's and
pgvector's, in a few minutes. Only `scout eval retrieval`, which compares them, and
`SCOUT_SEARCH_METHOD=brindle_index`, which searches with the first, need them
([why](ARCHITECTURE.md#4-retrieval)).

`scout graph --mermaid` prints the diagrams in
[ARCHITECTURE.md](ARCHITECTURE.md) and needs no database and no key. The remaining commands and flags are specified but not implemented. Each one exits 2 and names the milestone it lands in:

```bash
uv run scout ask "3-bed in Hackney under £60 a night, 5-star" --trace   # step table: M3.5

# Stored runs. These become replayable in M3.5.
uv run scout runs --last 20
uv run scout trace <run_id>
```

## Getting the data

Scout uses [Inside Airbnb](https://insideairbnb.com/get-the-data/) listings and reviews for London. You download them yourself, once, and then point `.env` at the local files. Nothing in Scout fetches from Inside Airbnb at runtime, and that is deliberate. Full instructions, along with the privacy rules Scout applies at load time, are in [docs/DATA.md](DATA.md).
