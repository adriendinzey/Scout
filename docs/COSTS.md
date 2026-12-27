# Scout — What it costs to run

By default one `scout ask` query can make up to 12 calls to Claude: one to parse the request, and up to 11 as the agent chooses its steps, one for each of its 10 tool calls and one to finish. A rejected parse is retried once, which makes 13. The agent stops once the query has cost $0.10. `--mode fixed` makes the Parse call and no other. The Answer will add one more when it is built. The only code that can reach the API is the boundary in `src/scout/llm/`. You supply your own `ANTHROPIC_API_KEY`, which is read from the environment and never committed, so running Scout costs whoever runs it rather than the author.

Four measures keep that cost down, and three of them are already implemented:

| Measure | State | Detail |
|---|---|---|
| Prompt caching | ✅ measured for Parse and the agent | The stable prefix is the grounding block together with the tool definitions, and it is byte-identical on every query, effort level included, with a test for it. The cache breakpoint is set at the boundary, and cache reads and writes are counted and priced. A cached prefix bills at 0.1×, but only once it clears the model's minimum cacheable length. That minimum is 512 tokens on `claude-haiku-5-5`, the default parse model. On the London snapshot Parse's prefix was 4,934 tokens on 2026-12-26. It was 3,790 when the figures that follow were measured. Over five real searches in a row on 2026-12-03, the first wrote it to the cache and the other four read all of it back. Those four calls cost $0.00013 to $0.00017 each, against $0.00057 for the first. The agent's prefix caches too: in both real runs every turn after the first read all of it back |
| A per-query ceiling | ✅ in the agent loop | `SCOUT_MAX_QUERY_COST_USD` defaults to $0.10. The loop checks it against the real token counts, Parse's included, before every model turn and every tool call, and stops with what it has already found. The agent's priced spend can pass it by the one turn that crossed it. Parse's second attempt is not checked first, and a call that timed out may have been billed without being priced |
| The Batch API | ⬜ M5 | The half-price rates are in the cost model already, but the evaluation harness that submits the batches is still to come |
| A backend switch | ✅ | `SCOUT_LLM_BACKEND=fake` is the default, and it returns scripted tool-use conversations without touching the network, so development and CI cost nothing. The unit suite also blocks socket access, so no unit test can reach the real API, and CI has no key |

Parse and the agent, and the answer when it is built, default to Claude Haiku 5.5, at $0.10 per million input tokens and $0.50 per million output tokens (prices checked 2026-12-01). A call whose prompt is over 100,000 tokens is billed at five times those rates, and Scout prices it that way, though Parse's prompt is about 5% of that length. Haiku 5.5 thinks before it answers unless it is told not to, and its thinking is billed as output, so Parse asks it for `low` effort. The agent, which has to reason about what to loosen, asks for `medium`.

Parse's five real searches cost $0.0011 in total. The prompt and the answer have grown since, and one parse on 2026-12-24 that read nothing from the cache cost $0.0009. The agent's two real queries cost $0.00329 and $0.00296, Parse included. `scout ask` prints the cost of every run, with Parse's share apart from the agent's. The real figure for each mode comes from the evaluation run.

Scout needs Claude API credits.
