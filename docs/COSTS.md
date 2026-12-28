# Scout — What it costs to run

By default one `scout ask` query can make up to 13 calls to Claude: one to parse the request, up to 11 as the agent chooses its steps, one for each of its 10 tool calls and one to finish, and one to write the answer. A rejected parse is retried once, which makes 14. After parsing, no further call is made once the query has cost $0.10. `--mode fixed` makes only the first and the last. When nothing was found, or too little time is left, the answer is written by code and costs nothing. The only code that can reach the API is the boundary in `src/scout/llm/`. You supply your own `ANTHROPIC_API_KEY`, which is read from the environment and never committed, so running Scout costs whoever runs it rather than the author.

Four measures keep that cost down, and three of them are already implemented:

| Measure | State | Detail |
|---|---|---|
| Prompt caching | ✅ measured for Parse, the agent and the answer | The stable prefix is the grounding block together with the tool definitions, and it is byte-identical on every query, effort level included, with a test for it. The cache breakpoint is set at the boundary, and cache reads and writes are counted and priced. A cached prefix bills at 0.1×, but only once it clears the model's minimum cacheable length. That minimum is 512 tokens on `claude-haiku-5-5`, the default parse model. On the London snapshot Parse's prefix was 4,934 tokens on 2026-12-26. It was 3,790 when the figures that follow were measured. Over five real searches in a row on 2026-12-03, the first wrote it to the cache and the other four read all of it back. Those four calls cost $0.00013 to $0.00017 each, against $0.00057 for the first. The agent's prefix caches too: in the first two real runs every turn after the first read all of it back. So does the answer's, 1,941 tokens then: eight of nine real answers in a row read it back |
| A per-query ceiling | ✅ in the agent loop and before the answer | `SCOUT_MAX_QUERY_COST_USD` defaults to $0.10. The loop checks it against the real token counts, Parse's included, before every model turn and every tool call, and stops with what it has already found. A query that reached it gets an answer written by code. The agent's priced spend can pass it by the one turn that crossed it, and so can the answer's one call. Parse's second attempt is not checked first, and a call that timed out may have been billed without being priced |
| The Batch API | ⬜ M5 | The half-price rates are in the cost model already, but the evaluation harness that submits the batches is still to come |
| A backend switch | ✅ | `SCOUT_LLM_BACKEND=fake` is the default, and it returns scripted tool-use conversations without touching the network, so development and CI cost nothing. The unit suite also blocks socket access, so no unit test can reach the real API, and CI has no key |

Parse, the agent and the answer default to Claude Haiku 5.5, at $0.10 per million input tokens and $0.50 per million output tokens (prices checked 2026-12-01). A call whose prompt is over 100,000 tokens is billed at five times those rates, and Scout prices it that way, though Parse's prompt is about 5% of that length. Haiku 5.5 thinks before it answers unless it is told not to, and its thinking is billed as output, so Parse asks it for `low` effort. So does the answer, though most of its reply is thinking at that level too. The agent, which has to reason about what to loosen, asks for `medium`.

Parse's five real searches cost $0.0011 in total. The prompt and the answer have grown since, and one parse on 2026-12-24 that read nothing from the cache cost $0.0009. The agent's two real queries cost $0.00329 and $0.00296, Parse included. Those two were before the answer was added. The first ten whole queries with an answer, on 2026-12-26, cost $0.0268 in all. Nine of those ten made an answer call, at $0.0012 on average; the tenth found nothing. **An answer now costs about $0.0017**, because it is sent more and may think for longer: nine calls on the same runs cost $0.0149, for 1,555 to 2,713 tokens of output each. With thinking turned off the same nine cost $0.0077, and were less reliable, so it stays on. `scout ask` prints the cost of every run, with the shares of Parse, the agent and the answer apart. The real figure for each mode comes from the evaluation run.

What a whole agent query has cost and taken, answer included, on the London index on 2026-12-26. The two rounds asked different requests, so the difference between them is not only the version.

| Version | Runs | Cost of a query | Time of a query | Of that, the answer's call |
|---|---|---|---|---|
| `abf55b9`, the first with an answer | 10, one of which found nothing | $0.0027 on average, $0.0014 to $0.0041 | 10 to 26 s | $0.0012 on average, 5 to 12 s |
| `14ba6bb`, after the fixes | 5 | $0.0038 on average, $0.0031 to $0.0053 | 19 to 23 s | $0.0018 on average, 8 to 11 s |
| `1948fc1`, with main picks and backups | 3 | $0.0034 on average, $0.0029 to $0.0038 | 21 to 26 s | $0.0012 on average, 3 to 9 s |

The versions are commits of the pull request that added the answer. The code has changed since `14ba6bb`, and no run has been paid for with it.

**An average hides the cache.** The runs of a round were made one after another, so all but the first read prompts the one before had cached. In the last round the first cost $0.0053, with nothing cached, and the four after it $0.0031 to $0.0040. A query by itself costs about what the first did.

Scout needs Claude API credits.
