# Scout — Does putting the filter in the index beat filtering afterwards?

**On these listings, no. pgvector wins.** Brindle, which is my own project, finds about as much as pgvector's
iterative scan and takes longer, on a new connection and on a used one. **Plain PostgreSQL finds more than
either.** It is slower than both at the median, unless the filters have ordinary indexes. Then its median is
quicker than Brindle's, but its slowest searches take far longer.

Two runs, each of 71 searches from the eval set for the ten nearest of 92,633 London listings:

| Run | Versions | Result, by rules set before both |
|---|---|---|
| 31 December 2026 | Brindle 0.5.0 and pgvector 1.0.0, the ones Scout installs now | **pgvector wins** |
| 30 December 2026 | Brindle 0.0.1 and pgvector 0.8.0 | [A trade-off](#the-first-run-brindle-001-and-pgvector-080) |

The method, what counts as a win, every choice that could tilt it, and what else differs between the runs
are in [EVALUATION.md](EVALUATION.md#retrieval). All of it was public before the second run. Each is
the only run made on its pair with these listings.

## Brindle against pgvector's iterative scan

| | Brindle 0.5.0 | pgvector 1.0.0, iterative scan | The difference, on average |
|---|---|---|---|
| Found of the true ten | 88.0% | 88.4% | **Unclear:** −0.4 points (−5.1 to +3.8) |
| Warm search, median and p95 | 14.2 and 61.4 ms | 4.5 and 48.4 ms | **Brindle is slower:** 10.8 ms (5.8 to 16.5) |
| First search on a connection, median | 22 ms | 10 ms | **Brindle is slower:** 11 ms (6 to 18) |
| Memory each connection holds | 4 MiB | 4 MiB | |

- **Brindle was the faster on 11 of the 71,** and nine of those are among the ten searches that fewer than ten
  listings match. Over those ten it took 13 ms less on average, and found 71% where the iterative scan found 82%.
  Brindle had found 84% of them in the first run, and pgvector the same 82%. Ten searches are too few to say
  that the newer Brindle finds less there.
- **On those ten, ordinary indexes beat both.** With PostgreSQL's own indexes on the filters, an exact scan found
  everything in 2.6 ms at the median.
- **It is slowest where a request names several areas or kinds:** 50 ms at the median against 4, though it found
  100% against 91%. Scout sends it a statement for each, which this version no longer needs. That does
  not explain the result: on the other 63 searches it is still 5.7 ms slower on average.
- **More effort costs Brindle more.** With `ef_search` at 200 it found 93% and the iterative scan 91%, in 38
  and 5 ms. At 400 it found 98% in 71 ms, and an exact scan finds everything in 38.
- **A possible reason, which was not tested:** Brindle keeps the filter values beside each link of its graph only up
  to 13 columns, and Scout's index has 29. Past that it reads another page for each listing it tests. It fits that Brindle
  is only 0.3 ms slower on the seven searches with no filter. But this version also looks further before
  it gives up, which costs time too.

## Against the others

- **Filtering afterwards still loses badly on what it finds.** It found 60% of the true ten and came back short on
  37 of 71 searches. Brindle found 28 points more, and took 19 ms longer. pgvector 1.0 no longer does this by
  default.
- **Exact search is the one to beat.** Reading every listing that meets the filter finds all ten each time, in
  38 ms at the median and 169 at p95. With ordinary indexes on the filters the median is 9 ms, but searches
  that 10,000 listings or more match still take about 167. Over all 71, whether that is quicker than Brindle
  is unclear: by 10 ms on average it is slower (−4 to +26). A Scout
  query spends about 20 seconds waiting for a model, so at 92,633 listings an exact scan would cost a guest
  nothing they could notice. A vector index should start to pay with many more listings, or many searches at
  once, and neither was measured.
- **What Scout ran until this result,** Brindle and then an exact scan when it comes back short, found 92.1% in
  15 ms at the median. It searches by exact scan now.
- **The labels tell most methods apart only a little.** Of the first five results, by Claude's labels Brindle had
  59 to 60% good, the iterative scan 61 to 63%, exact search 63% and filtering afterwards 45%. By my own, on
  ten queries, Brindle had 64 to 66% and exact search 58 to 60%, which is too few to say anything.

## What this does not say

- **That either is better in general.** It is one city, one machine, one search at a time, an index with 29 filter
  columns, and queries that Claude wrote.
- **How much a version changed.** The table was written again between the runs and PostgreSQL was updated, so
  milliseconds are to be compared within a run only.
- **That answers are good.** Finding the nearest listings is not finding the right ones.

## The page as it was printed

```
London 2026-06-19, 92,633 listings. 71 searches for the ten nearest, 64 of them filtered. 4 more match nothing.
Brindle 0.5.0 (bc83d275, 2026-12-28) and pgvector 1.0.0 (5ffa949c, 2026-12-08), both at ef_search 100. Scout 9f9999f8cbbca4.
Brindle is the author's own project. At 95%, at least one interval in twenty would look clear by chance alone, and this page has 15.
The main comparison, named before any run, is with pgvector, iterative scan, on what is found and on warm and cold time.
Its result: pgvector wins.

                                 found of  came back  warm, ms         cold, ms          memory of  index used
                                  true 10      short       p50    p95       p50    p95  connection   unsteered
Each vector index by itself
  pgvector, iterative, no cap       92.3%          0       4.6  454.6       9.6  469.7     3.9 MiB          47
  pgvector, iterative scan          88.4%          3       4.5   48.4       9.9   65.1     3.9 MiB          47
  Brindle                           88.0%          4      14.2   61.4      22.4   70.2     3.8 MiB          71
  pgvector, filtered afterwards     60.0%         37       3.6    4.6       8.0   10.3     3.8 MiB          47
No vector index
  Exact scan, filters indexed      100.0%          0       8.8  169.6         -      -           -          58
  Exact scan                       100.0%          0      37.8  169.0      45.3  174.5     3.7 MiB           -
Postgres choosing, with the filters indexed as well (pgvector's times run long: it converts each vector it compares)
  pgvector iterative, any plan      94.1%          0       4.5   18.3         -      -           -          32
  Brindle, any plan                 94.1%          0       5.3   19.8         -      -           -          27
What Scout runs, for a search of ten
  Brindle, then exact if short      92.1%          0      14.6   76.8      22.0   90.1     3.8 MiB          71

Brindle against each of the others. Unclear: the 95% interval holds zero.
                                               Brindle finds,           Brindle takes, warm,     Brindle takes, cold,
                                            points on average                  ms on average            ms on average
  pgvector, iterative scan        unclear -0.4 (-5.1 to +3.8)   slower +10.8 (+5.8 to +16.5)   slower +11 (+6 to +18)
                                       more on 13, less on 11             faster on 11 of 71       faster on 15 of 71
  pgvector, iterative, no cap    unclear -4.2 (-10.0 to +0.8)  faster -46.2 (-82.7 to -13.5)  faster -46 (-84 to -12)
                                       more on 10, less on 13             faster on 11 of 71       faster on 15 of 71
  pgvector, filtered afterwards   more +28.0 (+20.0 to +36.5)  slower +19.1 (+14.2 to +24.5)  slower +22 (+17 to +28)
                                        more on 35, less on 6              faster on 0 of 71        faster on 3 of 71
  Exact scan                       less -12.0 (-17.4 to -7.2)  faster -31.5 (-45.1 to -18.8)  faster -32 (-46 to -18)
                                        more on 0, less on 26             faster on 50 of 71       faster on 47 of 71
  Exact scan, filters indexed      less -12.0 (-17.4 to -7.2)  unclear -10.3 (-26.0 to +3.9)                        -
                                        more on 0, less on 26             faster on 32 of 71
With Postgres choosing for both (no word on time, for the reason above)
  pgvector iterative, any plan    unclear -0.0 (-2.4 to +2.7)                              -                        -
                                         more on 5, less on 7

By how many listings match, warm only: found of the true 10, and p50 in ms
                                         1-9        10-99      100-999  1,000-9,999      10,000+  any of several
  queries                                 10           11           21           16           13               8
  pgvector, iterative, no cap    100%  445.2   96%    4.9   97%    4.4   86%    4.1   82%    4.3      91%    4.1
  pgvector, iterative scan        82%   47.8   96%    4.8   93%    4.4   86%    4.0   82%    4.2      91%    4.2
  Brindle                         71%   33.9   99%   35.1   95%   14.2   87%    7.8   82%    4.7     100%   50.4
  pgvector, filtered afterwards   23%    3.6   56%    3.4   56%    3.4   77%    3.7   77%    4.1      70%    3.9
  Exact scan, filters indexed    100%    2.6  100%    3.9  100%    7.6  100%   18.0  100%  167.4     100%    9.1
  Exact scan                     100%   34.2  100%   34.3  100%   35.8  100%   45.8  100%  167.0     100%   36.4
  pgvector iterative, any plan   100%      -  100%      -   99%      -   90%      -   82%      -      92%      -
  Brindle, any plan              100%      -  100%      -  100%      -   89%      -   82%      -     100%      -
  Brindle, then exact if short   100%   70.3   99%   36.2   95%   14.6   87%    7.7   82%    4.8     100%   49.5

By search effort (ef_search), warm only: the same two figures
                                         40         100         200         400        1000
  queries                                71          71          71          71          71
  pgvector, iterative scan       85%    4.2  88%    4.5  91%    5.4  93%    7.7  95%   14.8
  Brindle                        81%    6.8  88%   14.2  93%   37.7  98%   70.9  99%  143.5
  pgvector, filtered afterwards  40%    2.8  60%    3.6  73%    4.6  82%    6.5  89%   12.7

Good answers among the first 5 (precision@5), by who judged them. A range: some were never judged
                                         a person          Claude  Claude, room to differ
  queries                                      10              61                      24
  the most any method could score           86.0%           80.0%                  100.0%
  pgvector, iterative, no cap      60.0% to 66.0%  63.0% to 63.3%          76.7% to 77.5%
  pgvector, iterative scan         60.0% to 66.0%  61.3% to 62.6%          76.7% to 77.5%
  Brindle                          64.0% to 66.0%  59.0% to 59.7%                   75.0%
  pgvector, filtered afterwards    58.0% to 64.0%           44.9%                   63.3%
  Exact scan                       58.0% to 60.0%           62.6%                   76.7%
  Brindle, then exact if short     64.0% to 66.0%  60.3% to 61.0%                   75.0%

Before quoting any of this
- Found of the true ten: recall@10 against an exact scan. A search that fewer than ten listings
  match is scored on those. Came back short: returned fewer than ten though more match.
- Index used, unsteered: how many searches Postgres answers from an index when left alone. To
  measure an index by itself it was steered there for the rest. More is not better. Before 0.4.0
  Brindle prices a search without looking at ef_search or at how few listings match, so Postgres
  takes it nearly every time.
- 8 searches ask for any of several areas or kinds. Brindle gets a statement for each, as Scout
  sends them: up to 4, so up to 4 times the effort, all of it timed. pgvector gets one with a list,
  as somebody using it would write.
- 7 give a length of stay, which is in no index and is tested on what a scan returns. Brindle, and
  pgvector filtering afterwards, can fall short for it. An iterative scan goes on until ten pass.
- 91,828 of the 92,633 vectors are stored outside their rows, in 206.6 MiB beside a table of 139.5
  MiB, and an exact scan fetches each one it compares from there. In their rows it would be faster.
  That favours both vector indexes, which hold copies of their own.
- pgvector's iterative scan stops after 20,000 rows, its default. With no cap it has the most rows
  and memory it accepts.
- The filters indexed: 29 ordinary indexes on the columns in Brindle's, 26.5 MiB together, built for
  this run and rolled back. No new connection has them, so they have no cold figure.
- The exact scan after a short search is Scout's own, and would help pgvector too. The agent asks
  for ten. Fixed mode asks for twenty, and so pays for that scan more often.
- Each search was timed 5 times warm and 2 cold. Cold is the first on a new connection, to a server
  with the data in memory. An exact scan used up to 3 processes at once, and a search of a vector
  index one.
- Brindle's index took 92 s to build and 199.9 MiB, with 30 columns. pgvector's took 42 s and 180.8
  MiB, with one. Both were held to one core. Each was built once, and another build of either could
  find slightly different listings.
- One city, one snapshot, one machine, and queries that Claude wrote. No person has checked the
  labels Claude made.
```

## The first run: Brindle 0.0.1 and pgvector 0.8.0

**A trade-off.** Brindle found about as much as pgvector's iterative scan. It was a little faster once a
connection was warm, and much slower on the first search.

What would count as a win was committed
([`7f69edd`](https://github.com/adriendinzey/Scout/commit/7f69edd85570124595fa3f89dfbfadf02d7d1901)) and
posted in the description of [#116](https://github.com/adriendinzey/Scout/pull/116) at 00:16 UTC on 31
December. The run started at 00:18, and GitHub keeps the description's history. The commit itself was
pushed only after the run.

### The first run against pgvector's iterative scan

| | Brindle | pgvector, iterative scan | The difference, on average |
|---|---|---|---|
| Found of the true ten | 89.3% | 88.3% | **Unclear:** +1.1 points (−2.4 to +4.7) |
| Warm search, median and p95 | 4.4 and 16.5 ms | 4.2 and 47.2 ms | **Brindle is faster:** 4.7 ms (1.6 to 8.1) |
| First search on a connection, median | 157 ms | 9 ms | **Brindle is slower:** 141 ms (137 to 146) |
| Memory each connection holds | 197 MiB | 4 MiB | |

- **The 4.7 ms comes from ten searches.** They are the ones that fewer than ten listings match, where
  Brindle averaged 9 ms and the iterative scan 45. Over the other 61 there is no
  clear difference: Brindle lost 9 ms on average on the eight that ask for any of several areas or
  kinds, and was 0.8 ms faster on the rest.
- **On those ten searches ordinary indexes beat both.** With PostgreSQL's own indexes on the filters, an
  exact scan found everything in 2.3 ms at the median. Brindle found 84% in 8.8 ms.
- **The slow start and the memory have one cause.** This version of Brindle decodes its whole index for
  each new connection and keeps the copy.
- **More effort helps Brindle find more.** With `ef_search` at 200 it found 95% and the iterative scan 91%,
  in 6.3 and 5.1 ms. At 1,000 it was 99% and 95%, in 58 and 14 ms.

### The first run against the others

- **Filtering afterwards loses badly.** pgvector's own default before 1.0 found 61% of the true ten, and
  came back short on 37 of 71 searches. Brindle found 28.5 points more. This is the comparison
  that would have made the best headline, which is why it was not the one chosen.
- **Exact search is hard to beat here.** Reading every listing that meets the filter finds all ten each
  time, in 46 ms at the median and 177 at p95. With ordinary PostgreSQL indexes on the filters the
  median is 9 ms. Those searches that many listings match still take about 175 ms. A Scout query spends
  about 20 seconds waiting for a model, so at 92,633 listings an exact scan would cost a guest nothing
  they could notice. A vector index should start to pay with many more listings, or many searches at
  once, and neither was measured.
- **The labels tell most methods apart only a little.** Of the first five results, by Claude's labels
  Brindle had 59 to 60% good, the iterative scan 61 to 62%, exact search 63% and filtering afterwards 46%.
  By my own, on ten queries, all of them are within a few points.

### The first run's page as it was printed

```
London 2026-06-19, 92,633 listings. 71 searches for the ten nearest, 64 of them filtered. 4 more match nothing.
Brindle 0.0.1 (025b1315, 2026-09-17) and pgvector 0.8.0 (2627c5ff, 2024-10-30), both at ef_search 100. Scout 7f69edd8557012.
Brindle is the author's own project. At 95%, at least one interval in twenty would look clear by chance alone, and this page has 15.
The main comparison, named before any run, is with pgvector, iterative scan, on what is found and on warm and cold time.
Its result: a trade-off.

                                 found of  came back  warm, ms         cold, ms          memory of  index used
                                  true 10      short       p50    p95       p50    p95  connection   unsteered
Each vector index by itself
  pgvector, iterative, no cap       92.1%          0       4.2  416.5       8.9  432.6     3.8 MiB          50
  Brindle                           89.3%          3       4.4   16.5     156.7  175.5   197.4 MiB          71
  pgvector, iterative scan          88.3%          3       4.2   47.2       8.9   61.5     3.8 MiB          50
  pgvector, filtered afterwards     60.8%         37       3.4    4.3       7.3    9.1     3.7 MiB          50
No vector index
  Exact scan, filters indexed      100.0%          0       9.2  176.1         -      -           -          63
  Exact scan                       100.0%          0      46.0  177.2      63.2  184.6     3.6 MiB           -
Postgres choosing, with the filters indexed as well (pgvector's times run long: it converts each vector it compares)
  pgvector iterative, any plan      93.9%          0       4.3   18.4         -      -           -          32
  Brindle, any plan                 91.1%          1       3.9   16.3         -      -           -          65
What Scout runs, for a search of ten
  Brindle, then exact if short      91.5%          0       4.2   52.4     157.8  216.7   197.4 MiB          71

Brindle against each of the others. Unclear: the 95% interval holds zero.
                                              Brindle finds,           Brindle takes, warm,        Brindle takes, cold,
                                           points on average                  ms on average               ms on average
  pgvector, iterative scan       unclear +1.1 (-2.4 to +4.7)     faster -4.7 (-8.1 to -1.6)  slower +141 (+137 to +146)
                                      more on 13, less on 11             faster on 50 of 71           faster on 0 of 71
  pgvector, iterative, no cap    unclear -2.8 (-7.5 to +1.1)  faster -57.5 (-91.9 to -27.6)    slower +89 (+53 to +120)
                                       more on 9, less on 13             faster on 50 of 71          faster on 10 of 71
  pgvector, filtered afterwards  more +28.5 (+20.3 to +37.0)     slower +3.2 (+2.2 to +4.4)  slower +152 (+150 to +154)
                                       more on 36, less on 6             faster on 25 of 71           faster on 0 of 71
  Exact scan                      less -10.7 (-15.3 to -6.8)  faster -57.0 (-68.8 to -46.3)     slower +80 (+68 to +91)
                                       more on 0, less on 29             faster on 71 of 71           faster on 9 of 71
  Exact scan, filters indexed     less -10.7 (-15.3 to -6.8)  faster -28.4 (-42.5 to -16.0)                           -
                                       more on 0, less on 29             faster on 43 of 71
With Postgres choosing for both (no word on time, for the reason above)
  pgvector iterative, any plan   unclear -2.9 (-6.2 to +0.3)                              -                           -
                                       more on 4, less on 14

By how many listings match, warm only: found of the true 10, and p50 in ms
                                         1-9        10-99      100-999  1,000-9,999      10,000+  any of several
  queries                                 10           11           21           16           13               8
  pgvector, iterative, no cap    100%  411.1   96%    4.9   97%    4.1   86%    3.8   82%    4.1      91%    4.0
  Brindle                         84%    8.8   99%    9.7   94%    4.8   88%    3.2   79%    3.3      99%   15.0
  pgvector, iterative scan        82%   46.4   96%    4.9   93%    4.1   86%    3.8   82%    4.1      91%    4.0
  pgvector, filtered afterwards   31%    3.3   55%    3.1   56%    3.2   78%    3.5   76%    3.9      69%    3.3
  Exact scan, filters indexed    100%    2.3  100%    3.7  100%    8.0  100%   20.2  100%  174.2     100%    9.4
  Exact scan                     100%   42.5  100%   42.0  100%   43.6  100%   56.1  100%  175.3     100%   45.4
  pgvector iterative, any plan   100%      -  100%      -   99%      -   90%      -   82%      -      92%      -
  Brindle, any plan               97%      -   99%      -   94%      -   88%      -   79%      -      99%      -
  Brindle, then exact if short   100%   51.8   99%    9.9   94%    4.5   88%    3.3   79%    3.3      99%   15.4

By search effort (ef_search), warm only: the same two figures
                                         40         100         200         400        1000
  queries                                71          71          71          71          71
  Brindle                        83%    3.0  89%    4.4  95%    6.3  98%   21.3  99%   57.5
  pgvector, iterative scan       85%    3.9  88%    4.2  91%    5.1  93%    7.3  95%   14.1
  pgvector, filtered afterwards  39%    2.6  61%    3.4  73%    4.3  82%    6.2  89%   12.1

Good answers among the first 5 (precision@5), by who judged them. A range: some were never judged
                                         a person          Claude  Claude, room to differ
  queries                                      10              61                      24
  the most any method could score           86.0%           80.0%                  100.0%
  pgvector, iterative, no cap      60.0% to 66.0%  62.6% to 63.0%          75.8% to 76.7%
  Brindle                          62.0% to 64.0%  59.3% to 60.0%                   75.8%
  pgvector, iterative scan         60.0% to 66.0%  61.0% to 62.3%          75.8% to 76.7%
  pgvector, filtered afterwards    58.0% to 64.0%           45.6%                   62.5%
  Exact scan                       58.0% to 60.0%           62.6%                   76.7%
  Brindle, then exact if short     62.0% to 64.0%  60.7% to 61.3%                   75.8%

Before quoting any of this
- Found of the true ten: recall@10 against an exact scan. A search that fewer than ten listings
  match is scored on those. Came back short: returned fewer than ten though more match.
- Index used, unsteered: how many searches Postgres answers from an index when left alone. To
  measure an index by itself it was steered there for the rest. More is not better. Before 0.4.0
  Brindle prices a search without looking at ef_search or at how few listings match, so Postgres
  takes it nearly every time.
- 8 searches ask for any of several areas or kinds. Brindle gets a statement for each, as Scout
  sends them: up to 4, so up to 4 times the effort, all of it timed. pgvector gets one with a list,
  as somebody using it would write.
- 7 give a length of stay, which is in no index and is tested on what a scan returns. Brindle, and
  pgvector filtering afterwards, can fall short for it. An iterative scan goes on until ten pass.
- 91,828 of the 92,633 vectors are stored outside their rows, in 193.8 MiB beside a table of 290.8
  MiB, and an exact scan fetches each one it compares from there. In their rows it would be faster.
  That favours both vector indexes, which hold copies of their own.
- pgvector's iterative scan stops after 20,000 rows, its default. With no cap it has the most rows
  and memory it accepts.
- The filters indexed: 29 ordinary indexes on the columns in Brindle's, 26.5 MiB together, built for
  this run and rolled back. No new connection has them, so they have no cold figure.
- The exact scan after a short search is Scout's own, and would help pgvector too. The agent asks
  for ten. Fixed mode asks for twenty, and so pays for that scan more often.
- Each search was timed 5 times warm and 2 cold. Cold is the first on a new connection, to a server
  with the data in memory. An exact scan used up to 3 processes at once, and a search of a vector
  index one.
- Brindle's index took 317 s to build and 183.7 MiB, with 30 columns. pgvector's took 46 s and 180.8
  MiB, with one. Both were held to one core. Each was built once, and another build of either could
  find slightly different listings.
- One city, one snapshot, one machine, and queries that Claude wrote. No person has checked the
  labels Claude made.
```
