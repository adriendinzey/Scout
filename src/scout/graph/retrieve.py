"""The Retrieve node: Parse's filters and semantic query in, ranked candidates out.

Deliberately thin. Embedding the query, fanning out over disjunctions, setting
`brindle.ef_search`, merging and recording the attempt all live in
`scout.retrieval.search`, because the agent's `search_listings` tool must run
that exact path too, and the tools layer may depend on retrieval but never on
the graph. Both modes searching through one implementation is what keeps their
comparison honest.

What belongs to the node is the graph's side of the contract: it consumes what
Parse produced, and it asks for the configured candidate pool -- the most the
later stages rank from.

Few or zero candidates is a normal outcome, not an error -- though not proof
that nothing more matches: the attempt records when conditions were applied
after the scan, which is when a short result says least. A search that *could
not run* raises instead, so the two are never confused.
"""

from __future__ import annotations

from scout.graph.parse import ParseResult
from scout.retrieval.search import Retriever, SearchResult


def retrieve(parsed: ParseResult, *, retriever: Retriever) -> SearchResult:
    """Search for what Parse understood, returning up to the candidate pool.

    Raises:
        RetrievalError: whenever the search could not run -- see
            `Retriever.search` for every cause. Never reported as an empty
            result.
    """
    return retriever.search(parsed.filters, parsed.semantic_query)
