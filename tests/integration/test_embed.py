"""What the embed step leaves in the database, and how it resumes.

The encoder is a fake: it returns a deterministic unit vector per document and
records every document it was asked to encode, which is how "no listing is
embedded twice" is checked rather than assumed. No model is loaded.

The listings are synthetic and live in a throwaway schema, so the sandbox's own
database -- which may hold a real, half-embedded corpus -- is left alone.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Iterator, Sequence

import psycopg
import pytest
from psycopg import sql
from psycopg.rows import TupleRow

from scout.config import get_settings
from scout.data.embed import EmbeddingError, EmbedReport, Progress, embed_listings
from scout.data.migrate import apply_migrations

pytestmark = pytest.mark.integration

TEST_SCHEMA = "scout_embed_test"
DIMS = 8
LISTINGS = 23
BATCH = 5

Connection = psycopg.Connection[TupleRow]


def vector_for(text: str) -> list[float]:
    """A unit vector that depends only on the text, so the stored one can be checked."""
    raw = [
        float((len(text) * (i + 3) + sum(map(ord, text[i::DIMS]))) % 97 + 1) for i in range(DIMS)
    ]
    norm = math.sqrt(sum(value * value for value in raw))
    return [value / norm for value in raw]


class FakeEncoder:
    """Records each document it encodes; can fail, or misbehave, on a chosen call."""

    def __init__(
        self,
        *,
        fail_on_call: int | None = None,
        transform: Callable[[list[float]], list[float]] | None = None,
        during_call: Callable[[int], None] | None = None,
    ) -> None:
        self.seen: list[str] = []
        self.calls = 0
        self._fail_on_call = fail_on_call
        self._transform = transform
        self._during_call = during_call

    def encode(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        self.calls += 1
        if self._during_call is not None:
            self._during_call(self.calls)
        if self.calls == self._fail_on_call:
            raise RuntimeError("simulated crash mid-run")
        self.seen.extend(texts)
        vectors = [vector_for(text) for text in texts]
        if self._transform is not None:
            vectors = [self._transform(vector) for vector in vectors]
        return vectors


def doc(index: int) -> str:
    return f"Synthetic listing {index}. Entire rental unit in Hackney, sleeps {index % 6 + 1}."


@pytest.fixture(scope="module")
def admin() -> Iterator[Connection]:
    dsn = get_settings().database_url
    try:
        connection = psycopg.connect(dsn, connect_timeout=5, autocommit=True)
    except psycopg.Error as exc:
        pytest.skip(f"database not reachable: {exc}")
    with connection:
        drop = sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(TEST_SCHEMA))
        connection.execute(drop)
        connection.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(TEST_SCHEMA)))
        _use_test_schema(connection)
        apply_migrations(connection)
        yield connection
        connection.execute(drop)


def _use_test_schema(conn: Connection) -> None:
    conn.execute(sql.SQL("SET search_path TO {}, public").format(sql.Identifier(TEST_SCHEMA)))


@pytest.fixture
def listings(admin: Connection) -> list[int]:
    """`LISTINGS` fresh synthetic listings, each with a document and no embedding."""
    admin.execute("TRUNCATE listings, neighbourhoods, room_types, property_types CASCADE")
    lookups = admin.execute(
        """
        WITH n AS (INSERT INTO neighbourhoods (name) VALUES ('Hackney') RETURNING id),
             r AS (INSERT INTO room_types (name) VALUES ('Entire home/apt') RETURNING id),
             p AS (INSERT INTO property_types (name) VALUES ('Entire rental unit') RETURNING id)
        SELECT n.id, r.id, p.id FROM n, r, p
        """
    ).fetchone()
    assert lookups
    ids: list[int] = []
    for index in range(LISTINGS):
        row = admin.execute(
            """
            INSERT INTO listings (
                source_listing_id, name, neighbourhood_id, room_type_id, property_type_id,
                latitude, longitude, accommodates, minimum_nights, number_of_reviews, doc_text
            ) VALUES (%s, %s, %s, %s, %s, 51.5, -0.1, 2, 1, 0, %s) RETURNING id
            """,
            (5_000 + index, f"Listing {index}", *lookups, doc(index)),
        ).fetchone()
        assert row
        ids.append(int(row[0]))
    return ids


@pytest.fixture(params=[True, False], ids=["autocommit", "transactional"])
def conn(request: pytest.FixtureRequest, admin: Connection) -> Iterator[Connection]:
    """The connection the embed step runs on, in both modes a caller might hand it."""
    connection = psycopg.connect(
        get_settings().database_url, connect_timeout=5, autocommit=request.param
    )
    with connection:
        _use_test_schema(connection)
        # Single-threaded tests: a run that waited on a lock another session
        # here holds would wait forever. Fail instead.
        connection.execute("SET lock_timeout = '2s'")
        if not request.param:
            connection.commit()  # SET opened a transaction; start the run idle
        yield connection


def run(
    conn: Connection,
    encoder: FakeEncoder,
    on_progress: Callable[[Progress], None] | None = None,
) -> EmbedReport:
    return embed_listings(
        conn, lambda: encoder, dims=DIMS, batch_size=BATCH, on_progress=on_progress
    )


def second_connection() -> Connection:
    """Another session on the test schema: a concurrent load, or a second run."""
    connection = psycopg.connect(get_settings().database_url, connect_timeout=5, autocommit=True)
    _use_test_schema(connection)
    # Everything here runs on one thread, so a session that waited on the
    # run's locks would wait forever: fail instead, and the test says why.
    connection.execute("SET lock_timeout = '2s'")
    return connection


def stored(admin: Connection) -> dict[int, list[float] | None]:
    rows = admin.execute("SELECT id, embedding::real[] FROM listings ORDER BY id").fetchall()
    return {int(row[0]): None if row[1] is None else list(row[1]) for row in rows}


def null_count(admin: Connection) -> int:
    row = admin.execute("SELECT count(*) FROM listings WHERE embedding IS NULL").fetchone()
    assert row
    return int(row[0])


class TestAFullRun:
    def test_every_listing_gets_the_vector_of_its_own_document(
        self, admin: Connection, conn: Connection, listings: list[int]
    ) -> None:
        report = run(conn, FakeEncoder())

        assert report.embedded == LISTINGS
        assert report.batches == math.ceil(LISTINGS / BATCH)
        assert report.missing == 0
        assert report.listings == LISTINGS
        texts = dict(admin.execute("SELECT id, doc_text FROM listings").fetchall())
        for listing_id, vector in stored(admin).items():
            assert vector is not None
            assert vector == pytest.approx(vector_for(texts[listing_id]), abs=1e-6)

    def test_progress_is_reported_once_per_batch_and_ends_at_the_total(
        self, conn: Connection, listings: list[int]
    ) -> None:
        seen: list[Progress] = []
        run(conn, FakeEncoder(), on_progress=seen.append)

        assert [p.embedded for p in seen] == [5, 10, 15, 20, 23]
        assert {p.total for p in seen} == {LISTINGS}

    def test_a_second_run_has_nothing_to_do(self, conn: Connection, listings: list[int]) -> None:
        run(conn, FakeEncoder())
        again = FakeEncoder()
        report = run(conn, again)

        assert again.calls == 0
        assert report.embedded == 0
        assert report.missing == 0

    def test_the_model_is_not_loaded_when_there_is_nothing_to_embed(
        self, conn: Connection, listings: list[int]
    ) -> None:
        run(conn, FakeEncoder())

        def must_not_load() -> FakeEncoder:
            raise AssertionError("the model was loaded with nothing to embed")

        report = embed_listings(conn, must_not_load, dims=DIMS, batch_size=BATCH)
        assert report.model_load_s == 0.0

    def test_an_empty_table_reports_no_listings_rather_than_none_missing(
        self, admin: Connection, conn: Connection, listings: list[int]
    ) -> None:
        admin.execute("TRUNCATE listings CASCADE")
        report = run(conn, FakeEncoder())
        assert (report.listings, report.missing) == (0, 0)

    def test_the_connection_is_left_idle(self, conn: Connection, listings: list[int]) -> None:
        run(conn, FakeEncoder())
        assert conn.info.transaction_status == psycopg.pq.TransactionStatus.IDLE


class TestResuming:
    def test_an_interrupted_run_keeps_its_batches_and_the_rerun_embeds_each_listing_once(
        self, admin: Connection, conn: Connection, listings: list[int]
    ) -> None:
        crashing = FakeEncoder(fail_on_call=3)
        with pytest.raises(EmbeddingError, match="simulated crash"):
            run(conn, crashing)
        # Two batches committed; the third never got a vector.
        assert null_count(admin) == LISTINGS - 2 * BATCH

        resumed = FakeEncoder()
        report = run(conn, resumed)

        assert report.embedded == LISTINGS - 2 * BATCH
        assert report.missing == 0
        encoded = Counter(crashing.seen + resumed.seen)
        assert set(encoded) == {doc(index) for index in range(LISTINGS)}
        assert max(encoded.values()) == 1, "a listing was encoded twice"

    def test_a_listing_whose_document_was_rewritten_is_embedded_again(
        self, admin: Connection, conn: Connection, listings: list[int]
    ) -> None:
        # What a load does when a listing's text changes: new doc, NULL vector.
        run(conn, FakeEncoder())
        admin.execute(
            "UPDATE listings SET doc_text = 'rewritten', embedding = NULL WHERE id = %s",
            (listings[7],),
        )
        again = FakeEncoder()
        report = run(conn, again)

        assert again.seen == ["rewritten"]
        assert report.embedded == 1
        assert stored(admin)[listings[7]] == pytest.approx(vector_for("rewritten"), abs=1e-6)


class TestWhatIsNeverWritten:
    def test_a_batch_with_one_bad_vector_writes_nothing(
        self, admin: Connection, conn: Connection, listings: list[int]
    ) -> None:
        def unnormalized(vector: list[float]) -> list[float]:
            return [value * 3 for value in vector]

        with pytest.raises(EmbeddingError, match=rf"listing {listings[0]}'s vector has norm 3"):
            run(conn, FakeEncoder(transform=unnormalized))
        assert null_count(admin) == LISTINGS

    def test_a_wrong_dimension_is_refused_before_anything_is_written(
        self, admin: Connection, conn: Connection, listings: list[int]
    ) -> None:
        with pytest.raises(EmbeddingError, match="dimensions, expected 8"):
            run(conn, FakeEncoder(transform=lambda vector: vector[:4] + [0.0] * 5))
        assert null_count(admin) == LISTINGS

    def test_a_document_cannot_change_while_its_batch_is_being_encoded(
        self, admin: Connection, conn: Connection, listings: list[int]
    ) -> None:
        """The batch's rows are claimed, so a vector always matches its document."""
        refused: list[str] = []

        def rewrite_mid_batch(call: int) -> None:
            if call != 1:
                return
            with second_connection() as other:
                other.execute("SET lock_timeout = '200ms'")
                try:
                    other.execute(
                        "UPDATE listings SET doc_text = 'changed underneath' WHERE id = %s",
                        (listings[2],),
                    )
                except psycopg.errors.LockNotAvailable as exc:
                    refused.append(str(exc))

        run(conn, FakeEncoder(during_call=rewrite_mid_batch))

        assert refused, "a document was rewritten while its vector was being computed"
        texts = dict(admin.execute("SELECT id, doc_text FROM listings").fetchall())
        assert stored(admin)[listings[2]] == pytest.approx(vector_for(texts[listings[2]]), abs=1e-6)


class TestWorkingAlongsideOtherSessions:
    def test_a_row_a_load_holds_is_passed_over_without_waiting_then_picked_up(
        self, admin: Connection, conn: Connection, listings: list[int]
    ) -> None:
        """Never waiting on a lock is what keeps embed out of a deadlock with a load."""
        with second_connection() as load, load.transaction():
            load.execute("SELECT 1 FROM listings WHERE id = %s FOR UPDATE", (listings[4],))
            report = run(conn, FakeEncoder())

        assert report.embedded == LISTINGS - 1
        assert report.missing == 1
        assert stored(admin)[listings[4]] is None

        again = FakeEncoder()
        run(conn, again)
        assert again.seen == [doc(4)]
        assert null_count(admin) == 0

    def test_two_overlapping_runs_never_encode_the_same_listing(
        self, admin: Connection, conn: Connection, listings: list[int]
    ) -> None:
        second = FakeEncoder()

        def start_a_second_run(call: int) -> None:
            # While the first run holds its first batch, a second run starts
            # and finishes: it must leave that batch alone and do the rest.
            if call == 1:
                with second_connection() as other:
                    run(other, second)

        first = FakeEncoder(during_call=start_a_second_run)
        run(conn, first)

        encoded = Counter(first.seen + second.seen)
        assert set(encoded) == {doc(index) for index in range(LISTINGS)}
        assert max(encoded.values()) == 1, "two runs encoded the same listing"
        assert len(first.seen) == BATCH
        assert null_count(admin) == 0


class TestWhatIsReported:
    def test_a_listing_with_no_document_is_counted_not_encoded(
        self, admin: Connection, conn: Connection, listings: list[int]
    ) -> None:
        admin.execute("UPDATE listings SET doc_text = NULL WHERE id = %s", (listings[0],))
        encoder = FakeEncoder()
        report = run(conn, encoder)

        assert len(encoder.seen) == LISTINGS - 1
        assert report.missing == 1
        assert report.missing_document == 1

    def test_a_connection_inside_a_transaction_is_refused(
        self, admin: Connection, listings: list[int]
    ) -> None:
        # Every per-batch commit would be a savepoint: an interrupt would lose
        # the whole run while looking like it had kept it.
        with psycopg.connect(get_settings().database_url) as conn:
            _use_test_schema(conn)
            with pytest.raises(EmbeddingError, match="open transaction"):
                run(conn, FakeEncoder())
        assert null_count(admin) == LISTINGS
