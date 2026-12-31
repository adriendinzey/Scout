# Evaluation

The query set and its relevance labels. Method: [`../docs/EVALUATION.md`](../docs/EVALUATION.md).

```
eval/
├── queries/queries.toml   ← committed: the queries and what each should parse to
├── labels/                ← GITIGNORED: one JSON file of judgements per query
└── runs/                  ← GITIGNORED: one file for each run
```

Claude drafted the queries and their expected filters. No person has reviewed the whole set yet.
After changing one, run `scout eval check`: the tests in CI have no London database, so
they cannot tell that a neighbourhood is misspelled.

**I judged the listings for 10 of the queries, and Claude judged them for 61.** The other four
match nothing. Each label says who made it, and `scout eval check` prints it.
[How far Claude's can be trusted](../docs/EVALUATION.md#2-the-eval-set).

## Labeling

```bash
uv sync --extra embed      # the embedding model, once
uv run scout eval check    # what each query matches, and how much is judged
uv run scout eval label    # judge listings, one key each
```

Run them from the repository root, in the main clone: labels are gitignored, so
the ones in a worktree are deleted with it. Neither command calls a paid API.

`label` shows one listing at a time under the query it was found for. Press **y**
if you would be glad to be shown it for that request, **n** if not. **s** skips,
**u** takes back the last answer, **x** moves to the next query, **q** quits.
After a query's last listing it stops once more, so that answer can be taken back
too. Every answer is saved as it is given, and the next run carries on from there.

- `--query SLUG` judges one query. Repeat it for several.
- `--depth 20` judges more listings per query, up to 100. Earlier answers are kept.
- One session at a time: a second one is refused, because it would overwrite answers.
- To judge a query again from the start, delete `labels/<slug>.json`.
- A listing Claude has judged counts as judged, so it is not asked about. To check
  Claude, judge into another directory and compare:
  `scout eval label --labels eval/labels/second --query SLUG`. Without Claude's file
  there, you are not told what it said.

The listings already satisfy the query's filters, so judge the rest of the
request: the setting, the character, the asks no filter covers. To keep the
answers consistent:

- **Picture who is asking and what they came to do.** A listing is relevant if that
  person would be glad to be shown it. "Decent" is enough. A place they would take only
  if there were nothing else is not.
- **Look for evidence of the main thing they asked for.** If nothing shows it, the
  listing is not relevant. "Vibrant" and "luxury" are advertising, and "very clean" does
  not mean modern.
- **A long minimum stay** is not enough to reject a listing when the request names no
  number of nights, if an ordinary visitor could still take it. A week is fine. Claude
  accepted some with a minimum of about a month, and none of two months or more.
- **Leave out dates**, and judge the rest. Nothing here can show whether a place is free.
- **Distances are not on the screen.** If a request turns on one, such as a walk to a
  station, and nothing the listing says settles it, press **s**. Claude was given distances.
- **Nothing left to judge**, because every ask was a filter: press **y**, unless something
  shown would put that person off, such as bad reviews or a place far too big for them.
- **A request about character:** open the full document first. The description is
  part of what was ranked, but it is not shown here. The last line of each listing
  gives the `scout data show-doc` command that prints it.

A guest-written name shows as `[name]`. The screen does show listing titles and
Scout's own ids, so never paste it into an issue or a PR.

To see how consistent your own answers are, judge some queries again into another
directory in the same way.

### What the words mean

Some requests can be read in more than one way. These are my readings, given while I judged
these queries. Claude judged its 61 queries after that:

| In the request | Read as |
|---|---|
| "somewhere arty" | An arty neighbourhood first, an arty home second |
| "smart, modern" | Everything works and is well kept, first. Modern style second |
| "light and uncluttered" | Light as the opposite of heavy, not daylight. I first said tidy and minimal, and after seeing some, spacious and tidy |
| "lots of pale wood" | It has to be seen. Calling itself Scandinavian is not enough |
| "close to bars and live music" | In the middle of it. A short Tube ride is acceptable, and a 20-minute walk is a stretch |
| "somewhere we can be loud", for four friends | No close neighbours, and near the nightlife. A bed each if the budget allows |

**Do not edit or remove a query once it has labels or a score.** A query Scout does
badly on is a finding.

## Comparing the search methods

```bash
uv run scout eval retrieval
```

This compares Brindle, pgvector and exact search on the queries that match anything, prints a
page and writes the run to `runs/`. It calls no model. [What it measures, and what could tilt
it](../docs/EVALUATION.md#retrieval).

- **It needs the machine to itself for about six minutes,** and stops if other work uses more
  than half a core. Close other sessions and stop other containers first.
- **It needs every query that matches anything to have a label,** so run it in the main clone.
- **It leaves no data and no index changed.** To see what ordinary indexes on the filters would
  do, it builds 29 of them in a transaction that is rolled back. Searches go on meanwhile, and
  anything that writes to `listings` waits until it ends. One trace stays: PostgreSQL's estimate
  of how many rows `listings` has is brought up to date, as `ANALYZE` would.
- `--cold-rounds` and `--warm-rounds` set how often each search is timed (2 and 5).

## Why labels and runs are not committed

Relevance labels name listings by their Airbnb id in one Inside Airbnb snapshot.
They are not portable across snapshots, and they are derived from data this
repository may not republish. `--labels` takes an empty directory
or one it has used before, and makes it ignore itself. The queries are original text, so they are committed.

Reports are published deliberately, by summarizing a named run into the README,
rather than by dumping every experiment into git.
