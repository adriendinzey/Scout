"""Turn each listing's `doc_text` into the vector Brindle searches.

Three things here are easy to get silently wrong, and each one is checked
rather than trusted:

**A listing with no vector is not in the corpus.** A ranked scan skips a NULL
embedding without an error, so a half-finished run looks like a smaller city,
not a failure. The run reports how many listings still lack a vector, and the
CLI refuses to call that success.

**Normalization and the operator class must agree.** The index ranks by cosine
distance (`<=>`) over unit vectors. Every vector is checked for the configured
dimension and a norm of ~1.0 before it is written: a wrong dimension would only
be refused much later, at `CREATE INDEX`, and a wrong norm would never be
refused at all, just rank neighbours wrongly.

**It runs for a while, so it resumes.** The work left is exactly the listings
whose embedding is NULL -- a load or `scout data docs` clears the embedding of
any document it rewrites -- so that selection *is* the resume point, and no
bookkeeping table can disagree with the data. Each batch commits on its own, so
an interrupt loses at most one batch.

`sentence_transformers` is imported only inside `load_encoder`. It pulls torch,
which lives behind the optional `embed` extra; nothing else in Scout may import
it, so the CLI, the unit tests, and CI all run without it.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Final, Protocol

import psycopg
from psycopg.rows import TupleRow

Connection = psycopg.Connection[TupleRow]

# float32 unit vectors land within ~1e-7 of 1.0; a vector the encoder forgot to
# normalize is off by far more than this (MiniLM's raw norms sit around 3-8).
NORM_TOLERANCE: Final = 1e-3

# Written to a session-local staging table with COPY, then applied with one
# UPDATE per batch: one round trip per batch instead of one per listing.
_CREATE_STAGE: Final = """
CREATE TEMP TABLE IF NOT EXISTS scout_embedding_stage (
    id        int4 NOT NULL,
    embedding float4[] NOT NULL
) ON COMMIT DELETE ROWS
"""

_COUNT_PENDING: Final = """
SELECT count(*) FROM listings WHERE embedding IS NULL AND doc_text IS NOT NULL
"""

# Keyset pagination on the primary key, so each batch is an index range scan
# rather than a sequential scan past every listing already embedded.
#
# FOR UPDATE claims the batch for as long as it is being encoded, so the
# document cannot change between being read and its vector being stored, and
# a second run cannot encode the same rows. SKIP LOCKED means this step never
# waits on a row lock: a row a running load or `scout data docs` holds is passed
# over, counted as still missing at the end, and picked up by the next run. A
# step that never waits on a row lock is never half of a deadlock, so it cannot
# abort the load either.
_NEXT_BATCH: Final = """
SELECT id, doc_text
FROM listings
WHERE embedding IS NULL AND doc_text IS NOT NULL AND id > %s
ORDER BY id
LIMIT %s
FOR UPDATE SKIP LOCKED
"""

_COPY_STAGE: Final = "COPY scout_embedding_stage (id, embedding) FROM STDIN"

_APPLY_STAGE: Final = """
UPDATE listings AS l
SET embedding = s.embedding::brindle_vector
FROM scout_embedding_stage AS s
WHERE l.id = s.id
"""

_COUNT_MISSING: Final = """
SELECT count(*),
       count(*) FILTER (WHERE embedding IS NULL),
       count(*) FILTER (WHERE embedding IS NULL AND doc_text IS NULL)
FROM listings
"""


class EmbeddingError(RuntimeError):
    """The embeddings could not be computed, checked, or written."""


class InvalidVectorError(EmbeddingError):
    """One vector in a batch failed its check; `position` says which."""

    def __init__(self, position: int, problem: str) -> None:
        super().__init__(f"vector {position} {problem}")
        self.position = position
        self.problem = problem


class Encoder(Protocol):
    """Anything that turns documents into vectors, one per document, in order."""

    def encode(self, texts: Sequence[str]) -> Sequence[Sequence[float]]: ...


class SentenceTransformerEncoder:
    """`sentence_transformers` behind the `Encoder` protocol, on CPU."""

    # Any: sentence_transformers ships no type information, and importing it at
    # module level to name the class is exactly what this module must not do.
    def __init__(self, model: Any, batch_size: int) -> None:
        self._model = model
        self._batch_size = batch_size

    def encode(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        # The library's own flag rather than dividing here: it normalizes in
        # the same float32 the vectors are stored in. `check_vectors` asserts
        # the result regardless, because a dropped flag fails silently.
        vectors = self._model.encode(
            list(texts),
            batch_size=self._batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        rows: list[list[float]] = vectors.tolist()
        return rows


def load_encoder(model_name: str, batch_size: int) -> SentenceTransformerEncoder:
    """Load the sentence-transformers model, downloading it on first use (~90 MB).

    Raises:
        EmbeddingError: if the `embed` extra is not installed, or the model
            cannot be loaded.
    """
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise EmbeddingError(
            "embedding needs the optional `embed` extra (it pulls torch); "
            "install it with: uv sync --extra embed"
        ) from exc
    try:
        model = SentenceTransformer(model_name, device="cpu")
    except (OSError, ValueError) as exc:
        raise EmbeddingError(f"could not load embedding model {model_name!r}: {exc}") from exc
    return SentenceTransformerEncoder(model, batch_size)


def check_vectors(
    vectors: Sequence[Sequence[float]], *, expected: int, dims: int
) -> list[list[float]]:
    """Return the vectors as plain float lists, or refuse the batch.

    Every vector must have exactly `dims` finite components and a Euclidean
    norm within `NORM_TOLERANCE` of 1.0, and there must be one per document.

    Raises:
        EmbeddingError: if the count is wrong.
        InvalidVectorError: naming the first vector that fails and why.
    """
    if len(vectors) != expected:
        raise EmbeddingError(
            f"the encoder returned {len(vectors)} vectors for {expected} documents"
        )
    checked: list[list[float]] = []
    for position, vector in enumerate(vectors):
        values = [float(value) for value in vector]
        if len(values) != dims:
            raise InvalidVectorError(
                position,
                f"has {len(values)} dimensions, expected {dims}; "
                "SCOUT_EMBEDDING_DIMS does not match SCOUT_EMBEDDING_MODEL",
            )
        if not all(math.isfinite(value) for value in values):
            raise InvalidVectorError(position, "contains a NaN or infinite component")
        norm = math.sqrt(math.fsum(value * value for value in values))
        if abs(norm - 1.0) > NORM_TOLERANCE:
            raise InvalidVectorError(
                position,
                f"has norm {norm:.4f}, expected 1.0; the index ranks by cosine "
                "distance over unit vectors, so unnormalized vectors rank wrongly",
            )
        checked.append(values)
    return checked


@dataclass(frozen=True, slots=True)
class Progress:
    """How far a run has got, for the progress line."""

    embedded: int
    total: int
    elapsed_s: float

    @property
    def rate(self) -> float:
        """Listings embedded per second so far; 0.0 before any time has passed."""
        return self.embedded / self.elapsed_s if self.elapsed_s > 0 else 0.0

    @property
    def eta_s(self) -> float | None:
        """Seconds left at the current rate, or None while there is no rate yet."""
        if self.rate <= 0:
            return None
        return max(self.total - self.embedded, 0) / self.rate

    def describe(self) -> str:
        percent = 100.0 * self.embedded / self.total if self.total else 100.0
        eta = "--" if self.eta_s is None else format_duration(self.eta_s)
        return (
            f"embedded {self.embedded:,}/{self.total:,} ({percent:.1f}%) "
            f"at {self.rate:.1f}/s, ETA {eta}"
        )


def format_duration(seconds: float) -> str:
    """`75` -> `1m15s`; `3725` -> `1h02m05s`. Whole seconds, rounded."""
    total = round(seconds)
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{secs:02d}s"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


@dataclass(frozen=True, slots=True)
class EmbedReport:
    """What `embed_listings` did, and what it left undone."""

    embedded: int
    batches: int
    # Loading the model, which a run with nothing to embed skips entirely.
    model_load_s: float
    # Encoding and writing, which is what the throughput is measured over.
    elapsed_s: float
    listings: int
    # Listings that still have no vector. Must be zero before the index is built:
    # left by an interrupt, or locked by a load while this run passed them.
    missing: int
    # Of those, the ones with no document to embed at all: `scout data docs`.
    missing_document: int

    @property
    def rate(self) -> float:
        """Listings embedded per second of encoding and writing."""
        return self.embedded / self.elapsed_s if self.elapsed_s > 0 else 0.0

    @property
    def complete(self) -> bool:
        """Every listing has a vector, and there was at least one listing.

        "Nothing missing" out of nothing is not success: it is embed run before
        load, and the index build after it would index an empty table.
        """
        return self.listings > 0 and self.missing == 0


def embed_listings(
    conn: Connection,
    make_encoder: Callable[[], Encoder],
    *,
    dims: int,
    batch_size: int,
    on_progress: Callable[[Progress], None] | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> EmbedReport:
    """Embed every listing whose embedding is NULL, committing once per batch.

    `make_encoder` is called once, and only if there is something to embed:
    loading the model costs seconds and, the first time, a download.

    Each batch is its own transaction, so an interrupt keeps every batch before
    it and loses at most the one in flight; re-running continues from the
    listings still NULL. Works on an autocommit connection or not, but not on
    one already inside a transaction, where every "commit" would be a savepoint
    and an interrupt would lose the whole run.

    Raises:
        EmbeddingError: if `conn` is inside a transaction, the model cannot be
            loaded, the encoder fails or returns a vector that fails
            `check_vectors` (nothing from that batch is written), or the
            database refuses a read or write.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size}")
    if conn.info.transaction_status != psycopg.pq.TransactionStatus.IDLE:
        raise EmbeddingError(
            "embed_listings commits per batch and cannot run inside an open transaction"
        )
    embedded = batches = 0
    model_load_s = 0.0
    last_id = 0
    try:
        with conn.cursor() as cur:
            with conn.transaction():
                cur.execute(_CREATE_STAGE)
                cur.execute(_COUNT_PENDING)
                total = _count(cur.fetchone())
            encoder: Encoder | None = None
            if total:
                loading = clock()
                encoder = make_encoder()
                model_load_s = clock() - loading
            start = clock()
            while encoder is not None:
                # The staging table empties on commit, and the batch's row locks
                # are released by it, so everything from claiming the rows to
                # storing their vectors shares this one transaction.
                with conn.transaction():
                    cur.execute(_NEXT_BATCH, (last_id, batch_size))
                    rows = cur.fetchall()
                    if not rows:
                        break
                    ids = [int(row[0]) for row in rows]
                    texts = [str(row[1]) for row in rows]
                    vectors = _encode(encoder, ids, texts, dims)
                    with cur.copy(_COPY_STAGE) as copy:
                        copy.set_types(["int4", "float4[]"])
                        for row in zip(ids, vectors, strict=True):
                            copy.write_row(row)
                    cur.execute(_APPLY_STAGE)
                embedded += len(ids)
                batches += 1
                last_id = ids[-1]
                if on_progress is not None:
                    on_progress(Progress(embedded, total, clock() - start))
            elapsed_s = clock() - start
            with conn.transaction():
                cur.execute(_COUNT_MISSING)
                counts = cur.fetchone()
    except psycopg.Error as exc:
        raise EmbeddingError(
            f"the database refused the embed step after {embedded:,} listings were "
            f"embedded (re-run to resume): {exc}"
        ) from exc
    if counts is None:  # count(*) always returns a row; this is for mypy
        raise EmbeddingError("counting the listings still missing an embedding returned no row")
    return EmbedReport(
        embedded=embedded,
        batches=batches,
        model_load_s=model_load_s,
        elapsed_s=elapsed_s,
        listings=int(counts[0]),
        missing=int(counts[1]),
        missing_document=int(counts[2]),
    )


def _count(row: TupleRow | None) -> int:
    if row is None:
        raise EmbeddingError("counting the listings to embed returned no row")
    return int(row[0])


def _encode(
    encoder: Encoder, ids: Sequence[int], texts: Sequence[str], dims: int
) -> list[list[float]]:
    span = f"listings {ids[0]}..{ids[-1]}"
    try:
        vectors = encoder.encode(texts)
    except (RuntimeError, ValueError, MemoryError) as exc:
        raise EmbeddingError(f"encoding {span} failed: {exc}") from exc
    try:
        return check_vectors(vectors, expected=len(texts), dims=dims)
    except InvalidVectorError as exc:
        # Named by listing, not by position in the batch: every re-run stops at
        # the same document until it is fixed, so the operator needs its id
        # (`scout data show-doc <id>`).
        raise EmbeddingError(
            f"listing {ids[exc.position]}'s vector {exc.problem}; nothing from {span} "
            f"was written, and every re-run will stop here until that document is fixed"
        ) from exc
    except EmbeddingError as exc:
        raise EmbeddingError(f"{span}: {exc}") from exc
