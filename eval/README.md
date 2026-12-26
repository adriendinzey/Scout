# Evaluation

The query set and its relevance labels. Method: [`../docs/EVALUATION.md`](../docs/EVALUATION.md).

```
eval/
├── queries/queries.toml   ← committed: the queries and what each should parse to
├── labels/                ← GITIGNORED: one JSON file of judgements per query
└── runs/                  ← GITIGNORED: report output from each named run
```

Claude drafted the queries and their expected filters. No person has reviewed the whole set yet.
After changing one, run `scout eval check`: the tests in CI have no London database, so
they cannot tell that a neighbourhood is misspelled.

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

The listings already satisfy the query's filters, so judge the rest of the
request: the setting, the character, the asks no filter covers. To keep the
answers consistent:

- **Something the screen cannot settle**, such as a date or a walk to a station:
  leave it out, and judge the rest.
- **Nothing left to judge**, because every ask was a filter: press **y**, unless
  something shown contradicts the request.
- **A request about character:** open the full document first. The description is
  part of what was ranked, but it is not shown here. The last line of each listing
  gives the `scout data show-doc` command that prints it.

A guest-written name shows as `[name]`. The screen does show listing titles and
Scout's own ids, so never paste it into an issue or a PR.

To see how consistent the answers are, judge some queries again into another
directory: `scout eval label --labels eval/labels/second --query SLUG`.

**Do not edit or remove a query once it has labels or a score.** A query Scout does
badly on is a finding.

## Why labels and runs are not committed

Relevance labels name listings by their Airbnb id in one Inside Airbnb snapshot.
They are not portable across snapshots, and they are derived from data this
repository may not republish. `--labels` takes an empty directory
or one it has used before, and makes it ignore itself. The queries are original text, so they are committed.

Reports are published deliberately, by summarizing a named run into the README,
rather than by dumping every experiment into git.
