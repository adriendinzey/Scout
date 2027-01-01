# Scout — The first real runs

The listing data behind these runs comes from [Inside Airbnb](http://insideairbnb.com),
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Both runs are from before Scout wrote an answer, so neither shows one.** A run now prints its answer first, with a trace like these under it.

This is the agent on the real model and the real London index, on 2026-12-26, with Brindle 0.0.1. Newer versions have no cold first search like the one it shows. It is what `scout ask --redact` printed then, made through a small script that calls the same code, saves every form of the output, and lowers the cost ceiling to $0.03. Redaction leaves out what the agent wrote after reading listing titles. The eight listings are cut as well, because this repository holds no listing data.

```
Query:       3-bed in Hackney under £60 a night, 5-star, good for working remotely
Mode:        agent (Claude chooses each step)
Parsed:      neighbourhoods=[Hackney], max_price=£60, min_bedrooms=3, min_rating=5
Search text: "good for working remotely"
Suggested:   Dedicated workspace. Hinted at and not asked for, so not required

 #  Tool             Filters, compared with the request               Came back                 Took
 1  count_matches    as asked                                         1 match                 244 ms
 2  count_matches    without min_rating                               8 matches                43 ms
 3  search_listings  as asked                                         1 listing               869 ms
                     cold: the first search on this connection, which loads the index
                     the index found only 0, so every searchable listing was checked, which found
                       all 1
                     leaves out listings that do not state their bedrooms, price or rating
 4  search_listings  without min_rating                               8 listings (limit)      221 ms
                     the index found only 7, so every searchable listing was checked, which found
                       the closest 8
                     leaves out listings that do not state their bedrooms or price
 5  count_matches    plus amenities [Dedicated workspace], without    3 matches                41 ms
                     min_rating

Stopped:     the agent decided it was done (finished)
Searched:    each compared with the request, not with the search before
             step 3, as asked: 1 listing
             step 4, without min_rating: 8 listings (limit)
Agent says:  (explanation removed)
Results:     8 listings, closest first. A search stopped at its limit of 8, so more may match.
Not met:     min_rating=5. The search loosened these, so some listings here may not meet them

Took:        9.7 s: parse 1.7 s, 5 tool calls 1.4 s (2 of them searches), and the rest waiting for
             the agent to choose
Cost:        $0.00296 for 5 model calls: 1 to parse ($0.00073), 4 by the agent ($0.00223)
Tokens:      5,601 input, 11,595 written to the cache, 19,983 read from the cache, 1,501 output
Startup:     6.5 s before that, loading the embedding model and connecting to the database
```

The request is hard on purpose: one listing in 92,633 meets it. The agent counted before it searched, saw that the rating excluded seven of the eight that met everything else, and dropped only that filter. These are its closing words, quoted after a check that they name no listing or host, with one listing's details cut:

> "Only one Hackney listing meets all of your filters […]. Dropping the 5-star floor gives eight listings, all under £60 with 3 or more bedrooms, but most are unrated or have few reviews, so the rating floor was what removed nearly all of them. Adding a dedicated workspace leaves three of those eight, which is a useful bonus but not a requirement."

Every claim in it was checked against the saved results and exact counts, and was true. **True is not the same as useful.** Seven of the eight are private rooms for one guest, in homes with three or more bedrooms, which is probably not what "3-bed" meant. The agent did not say so, although its instructions ask it to say when what it found does not really suit the request. The cut part describes a single listing, although its instructions say "Do not name or list the listings".

The index by itself missed that one listing. Checking every listing found it ([why](ARCHITECTURE.md#how-it-runs)). Since 31 December 2026 a search reads every listing and uses no index.

**The run before this one went wrong**, on the same request the day before. The agent said that no listing met the request when one did, that it had not loosened the rating when it had, and that Scout cannot filter on a workspace when it can. Four things changed in between. A search that comes back short checks every listing. Each search result tells the agent which of the request's filters it let go. The agent is told which amenities a request hints at. And its instructions were rewritten to rule out each of these mistakes, so part of the improvement may be that it was told not to make them. One run without them does not show that they are gone. The evaluation has to.

| Same request, one run each, startup of 5 to 7 s not counted | Agent, 2026-12-25 | Agent, 2026-12-26 | Fixed, 2026-12-25 |
|---|---|---|---|
| Tool calls, and searches among them | 6, 2 | 5, 2 | 11, 3 |
| Filters given up | The rating | The rating | Hackney, and one bedroom |
| Listings returned | 5 | 8 | 20 |
| Entire homes among them | 0 | 1 | 7 |
| Time | 13.1 s | 9.7 s | 2.2 s |
| Cost | $0.00329 | $0.00296 | $0.00016 |

Fixed mode's cost is not like for like: its run read Parse's prompt from the cache, and both agent runs paid about $0.0006 to write it there. It has not run on the real model since the search changed. Parse is not consistent either: over these runs it read "5-star" as a rating of at least 4.5 once and 5 twice.
