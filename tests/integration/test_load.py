"""What a load actually leaves in the database.

Run against a synthetic snapshot, never real listings: the fixture is shaped
like the London file -- the same columns in the same order, including the
personal ones the parsers are supposed to drop -- but every row in it is made
up, which is what lets it live in the repository at all.

The migrations are applied into a throwaway schema, so the sandbox's own
database is left alone and the test can be run again.
"""

from __future__ import annotations

import csv
import gzip
import logging
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, ClassVar

import psycopg
import pytest
from psycopg import sql
from psycopg.rows import TupleRow
from scripts import fill_longest_stays
from scripts.fill_longest_stays import Filled, fill

from scout.config import get_settings
from scout.data import document as document_module
from scout.data.document import (
    NAME_PLACEHOLDER,
    DocumentError,
    read_document,
    write_documents,
)
from scout.data.index import BRINDLE_INDEX, PGVECTOR_INDEX
from scout.data.load import LoadError, LoadReport, load_into
from scout.data.migrate import apply_migrations
from scout.data.parsers import MIN_PROPERTY_TYPE_LISTINGS, OTHER_PROPERTY_TYPE

pytestmark = pytest.mark.integration

TEST_SCHEMA = "scout_load_test"

SNAPSHOT_DATE = date(2026, 6, 19)
MAX_REVIEWS = 2
INDEXES = (BRINDLE_INDEX, PGVECTOR_INDEX)

# The columns the snapshot ships, in its order. The personal ones are here on
# purpose: a loader can only be shown dropping them if they were present.
LISTING_HEADER = (
    "id",
    "listing_url",
    "name",
    "description",
    "host_id",
    "host_url",
    "host_name",
    "host_about",
    "host_thumbnail_url",
    "host_picture_url",
    "host_is_superhost",
    "neighbourhood_cleansed",
    "latitude",
    "longitude",
    "property_type",
    "room_type",
    "accommodates",
    "bathrooms",
    "bathrooms_text",
    "bedrooms",
    "beds",
    "amenities",
    "price",
    "minimum_nights",
    "maximum_nights",
    "number_of_reviews",
    "review_scores_rating",
    "review_scores_location",
    "review_scores_cleanliness",
    "instant_bookable",
)

REVIEW_HEADER = ("listing_id", "id", "date", "reviewer_id", "reviewer_name", "comments")

# One distinctive string in every personal column, so a test can look for it in
# the database rather than asking whether a column exists. Neither appears in
# any column Scout keeps, which is what makes them worth searching for.
HOST_NAME = "Zephyrine"
REVIEWER_NAME = "Quillon"
# A name written into the body of a review, which is a different problem from a
# name in a column: guests do it constantly. The review is stored raw, for
# citation; the scrubber removes the name from the document that is embedded,
# and later from anything that displays it.
NAME_INSIDE_A_REVIEW = "Marisol"

CANAL = 1
PARK_ROOM = 2
LIGHTHOUSE = 3
UNUSABLE = 4
ABSENT_FROM_LISTINGS = 999
# Enough listings of one type to clear the rare-type threshold, so the
# collapsing under test is the production rule rather than a test-only one.
FILLER_IDS = tuple(range(100, 100 + MIN_PROPERTY_TYPE_LISTINGS + 5))


def listing(source_id: int, **overrides: str) -> dict[str, str]:
    """One row in the snapshot's shape, with sensible London-ish defaults."""
    row = {
        "id": str(source_id),
        "listing_url": f"https://www.airbnb.com/rooms/{source_id}",
        "name": f"Listing {source_id}",
        "description": "A place to stay.",
        "host_id": str(500_000 + source_id),
        "host_url": f"https://www.airbnb.com/users/show/{500_000 + source_id}",
        "host_name": HOST_NAME,
        "host_about": f"{HOST_NAME} has hosted for years.",
        "host_thumbnail_url": "https://example.invalid/thumb.jpg",
        "host_picture_url": "https://example.invalid/pic.jpg",
        "host_is_superhost": "f",
        "neighbourhood_cleansed": "Hackney",
        "latitude": "51.5450",
        "longitude": "-0.0553",
        "property_type": "Entire rental unit",
        "room_type": "Entire home/apt",
        "accommodates": "2",
        "bathrooms": "1.0",
        "bathrooms_text": "1 bath",
        "bedrooms": "1",
        "beds": "1",
        "amenities": '["Wifi", "Kitchen"]',
        "price": "$150.00",
        "minimum_nights": "2",
        "maximum_nights": "365",
        "number_of_reviews": "0",
        "review_scores_rating": "4.80",
        "review_scores_location": "4.70",
        "review_scores_cleanliness": "4.90",
        # Empty for every row of the real snapshot, which is the case that
        # forced the column to become nullable.
        "instant_bookable": "",
    }
    return row | overrides


def review(source_listing_id: int, when: str, comments: str) -> dict[str, str]:
    return {
        "listing_id": str(source_listing_id),
        "id": str(abs(hash((source_listing_id, when))) % 10_000_000),
        "date": when,
        "reviewer_id": "873421",
        "reviewer_name": REVIEWER_NAME,
        "comments": comments,
    }


def default_listings() -> list[dict[str, str]]:
    return [
        listing(
            CANAL,
            name="Canalside studio",
            description="Quiet, two minutes from the water.",
            host_is_superhost="t",
            amenities='["Wifi", "Kitchen", "Dedicated workspace"]',
            price="$1,234.00",
            maximum_nights="7",
            number_of_reviews="4",
        ),
        listing(
            PARK_ROOM,
            name="Bright room by the park",
            neighbourhood_cleansed="Islington",
            room_type="Private room",
            property_type="Private room in home",
            bathrooms_text="1 shared bath",
            # The same amenity, written the way a minority of listings write it.
            amenities='["wifi", "Iron"]',
            # A third of London's listings carry no price at all.
            price="",
            number_of_reviews="1",
        ),
        listing(
            LIGHTHOUSE,
            name="A night in a lighthouse",
            property_type="Lighthouse",
            bathrooms_text="Shared half-bath",
            price="$300.00",
            maximum_nights="",
        ),
        # NOT NULL in the schema, missing in the file: five real London listings
        # look like this, and half a listing is not stored.
        listing(UNUSABLE, name="Missing its minimum stay", minimum_nights=""),
        *(listing(source_id) for source_id in FILLER_IDS),
    ]


def default_reviews() -> list[dict[str, str]]:
    return [
        review(CANAL, "2024-01-01", "Oldest, and should not survive the cap."),
        review(CANAL, "2025-01-01", "Older, and should not survive the cap either."),
        review(CANAL, "2025-06-01", "Second most recent."),
        review(CANAL, "2025-06-02", "Most recent."),
        review(PARK_ROOM, "2025-05-05", f"{NAME_INSIDE_A_REVIEW} was a wonderful host."),
        review(UNUSABLE, "2025-05-05", "For a listing that could not be stored."),
        review(ABSENT_FROM_LISTINGS, "2025-05-06", "For a listing not in this snapshot."),
        review(ABSENT_FROM_LISTINGS, "2025-05-07", "Also for a listing not in this snapshot."),
    ]


@dataclass(frozen=True, slots=True)
class Snapshot:
    """A pair of gzipped CSVs on disk, rewritable between loads."""

    listings_csv: Path
    reviews_csv: Path

    def write(
        self, listings: Sequence[dict[str, str]], reviews: Sequence[dict[str, str]]
    ) -> Snapshot:
        _write_csv(self.listings_csv, LISTING_HEADER, listings)
        _write_csv(self.reviews_csv, REVIEW_HEADER, reviews)
        return self


def _write_csv(path: Path, header: Sequence[str], rows: Sequence[dict[str, str]]) -> None:
    with gzip.open(path, mode="wt", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(header))
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture(scope="module")
def conn() -> Iterator[psycopg.Connection[TupleRow]]:
    dsn = get_settings().database_url
    try:
        connection = psycopg.connect(dsn, connect_timeout=5, autocommit=True)
    except psycopg.Error as exc:
        pytest.skip(f"database not reachable: {exc}")
    with connection:
        yield connection


@pytest.fixture(scope="module")
def schema(conn: psycopg.Connection[TupleRow]) -> Iterator[None]:
    """Scout's schema, applied fresh into a namespace this test owns."""
    drop = sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(TEST_SCHEMA))
    conn.execute(drop)
    conn.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(TEST_SCHEMA)))
    conn.execute(sql.SQL("SET search_path TO {}, public").format(sql.Identifier(TEST_SCHEMA)))
    apply_migrations(conn)
    yield
    conn.execute(drop)


@pytest.fixture
def snapshot(tmp_path: Path) -> Snapshot:
    return Snapshot(tmp_path / "listings.csv.gz", tmp_path / "reviews.csv.gz")


def load(
    conn: psycopg.Connection[TupleRow], snapshot: Snapshot, *, max_reviews: int = MAX_REVIEWS
) -> LoadReport:
    return load_into(
        conn,
        listings_csv=snapshot.listings_csv,
        reviews_csv=snapshot.reviews_csv,
        snapshot_date=SNAPSHOT_DATE,
        city="London",
        max_reviews_per_listing=max_reviews,
    )


@pytest.fixture
def loaded(
    conn: psycopg.Connection[TupleRow], schema: None, snapshot: Snapshot
) -> tuple[LoadReport, Snapshot]:
    snapshot.write(default_listings(), default_reviews())
    return load(conn, snapshot), snapshot


def embed(conn: psycopg.Connection[TupleRow], source_id: int) -> None:
    """Give a listing a stand-in embedding, as the embed step would."""
    conn.execute(
        "UPDATE listings SET embedding = %s::real[]::brindle_vector WHERE source_listing_id = %s",
        ([0.1, 0.2, 0.3], source_id),
    )


def longest_stays(conn: psycopg.Connection[TupleRow]) -> dict[int, int | None]:
    """Of the three listings written by hand, by their ids in the file."""
    rows = conn.execute(
        "SELECT source_listing_id, maximum_nights FROM listings WHERE source_listing_id = ANY(%s)",
        ([CANAL, PARK_ROOM, LIGHTHOUSE],),
    )
    return {int(source_id): nights for source_id, nights in rows}


def scalar(conn: psycopg.Connection[TupleRow], query: str, *args: object) -> object:
    row = conn.execute(query, args or None).fetchone()
    assert row is not None
    return row[0]


class TestWhatOneLoadWrites:
    def test_listings_reviews_and_every_lookup_are_populated(
        self, conn: psycopg.Connection[TupleRow], loaded: tuple[LoadReport, Snapshot]
    ) -> None:
        report, _ = loaded
        expected_listings = len(default_listings()) - 1  # the unusable one

        assert report.listings_seen == len(default_listings())
        assert report.listings_loaded == expected_listings
        assert scalar(conn, "SELECT count(*) FROM listings") == expected_listings
        assert scalar(conn, "SELECT count(*) FROM neighbourhoods") == 2
        assert scalar(conn, "SELECT count(*) FROM room_types") == 2
        assert scalar(conn, "SELECT count(*) FROM amenities") >= 4
        assert scalar(conn, "SELECT count(*) FROM reviews") == report.reviews_kept

    def test_a_listings_fields_survive_the_round_trip(
        self, conn: psycopg.Connection[TupleRow], loaded: tuple[LoadReport, Snapshot]
    ) -> None:
        row = conn.execute(
            "SELECT l.name, n.name, r.name, p.name, l.price_gbp, l.accommodates, "
            "l.bathrooms, l.rating, l.host_is_superhost, l.amenities "
            "FROM listings l "
            "JOIN neighbourhoods n ON n.id = l.neighbourhood_id "
            "JOIN room_types r ON r.id = l.room_type_id "
            "JOIN property_types p ON p.id = l.property_type_id "
            "WHERE l.source_listing_id = %s",
            (CANAL,),
        ).fetchone()

        assert row == (
            "Canalside studio",
            "Hackney",
            "Entire home/apt",
            "Entire rental unit",
            pytest.approx(1234.00),
            2,
            pytest.approx(1.0),
            pytest.approx(4.80),
            True,
            ["Wifi", "Kitchen", "Dedicated workspace"],
        )

    def test_a_listing_with_no_price_is_null_rather_than_free(
        self, conn: psycopg.Connection[TupleRow], loaded: tuple[LoadReport, Snapshot]
    ) -> None:
        assert (
            scalar(conn, "SELECT price_gbp FROM listings WHERE source_listing_id = %s", PARK_ROOM)
            is None
        )
        # And the NULL behaves the way the schema's comment says it does.
        assert scalar(conn, "SELECT count(*) FROM listings WHERE price_gbp < 1000000") == (
            len(default_listings()) - 2
        )

    def test_instant_bookable_is_unknown_rather_than_false(
        self, conn: psycopg.Connection[TupleRow], loaded: tuple[LoadReport, Snapshot]
    ) -> None:
        """The snapshot stopped publishing the column; NULL is what it now says."""
        assert scalar(conn, "SELECT count(*) FROM listings WHERE instant_bookable IS NOT NULL") == 0

    def test_the_longest_stay_is_kept_and_unknown_where_the_file_says_none(
        self, conn: psycopg.Connection[TupleRow], loaded: tuple[LoadReport, Snapshot]
    ) -> None:
        assert longest_stays(conn) == {CANAL: 7, PARK_ROOM: 365, LIGHTHOUSE: None}
        assert loaded[0].longest_stays_unread == 0, "none is not one that could not be read"

    def test_a_half_bath_is_half_a_bathroom(
        self, conn: psycopg.Connection[TupleRow], loaded: tuple[LoadReport, Snapshot]
    ) -> None:
        assert scalar(
            conn, "SELECT bathrooms FROM listings WHERE source_listing_id = %s", LIGHTHOUSE
        ) == pytest.approx(0.5)

    def test_a_rare_property_type_is_collapsed(
        self, conn: psycopg.Connection[TupleRow], loaded: tuple[LoadReport, Snapshot]
    ) -> None:
        """One lighthouse cannot support a filter, and costs a line in the prompt."""
        report, _ = loaded
        assert report.property_types_collapsed == 2

        collapsed = scalar(
            conn,
            "SELECT p.name FROM listings l JOIN property_types p ON p.id = l.property_type_id "
            "WHERE l.source_listing_id = %s",
            LIGHTHOUSE,
        )
        assert collapsed == OTHER_PROPERTY_TYPE
        assert scalar(conn, "SELECT count(*) FROM property_types WHERE name = 'Lighthouse'") == 0

    def test_one_amenity_written_two_ways_is_one_amenity(
        self, conn: psycopg.Connection[TupleRow], loaded: tuple[LoadReport, Snapshot]
    ) -> None:
        """Splitting an amenity across spellings would also split its count.

        The indexed amenity selection is ranked on those counts, so the more
        common spelling wins for both listings.
        """
        assert scalar(conn, "SELECT count(*) FROM amenities WHERE lower(name) = 'wifi'") == 1
        assert scalar(
            conn, "SELECT amenities FROM listings WHERE source_listing_id = %s", PARK_ROOM
        ) == ["Wifi", "Iron"]

    def test_the_snapshot_this_data_came_from_is_recorded(
        self, conn: psycopg.Connection[TupleRow], loaded: tuple[LoadReport, Snapshot]
    ) -> None:
        """Listing ids are not stable between releases; a number needs its date."""
        report, _ = loaded
        row = conn.execute(
            "SELECT snapshot_date, city, listing_count, review_count FROM data_snapshot"
        ).fetchone()
        assert row == (SNAPSHOT_DATE, "London", report.listings_loaded, report.reviews_kept)


class TestReviews:
    def test_only_the_most_recent_reviews_per_listing_are_kept(
        self, conn: psycopg.Connection[TupleRow], loaded: tuple[LoadReport, Snapshot]
    ) -> None:
        kept = conn.execute(
            "SELECT r.date, r.comments FROM reviews r JOIN listings l ON l.id = r.listing_id "
            "WHERE l.source_listing_id = %s ORDER BY r.date DESC",
            (CANAL,),
        ).fetchall()

        assert [row[0] for row in kept] == [date(2025, 6, 2), date(2025, 6, 1)]
        assert all("should not survive" not in row[1] for row in kept)

    def test_no_listing_exceeds_the_cap(
        self, conn: psycopg.Connection[TupleRow], loaded: tuple[LoadReport, Snapshot]
    ) -> None:
        most = scalar(
            conn,
            "SELECT coalesce(max(per_listing), 0) FROM "
            "(SELECT count(*) AS per_listing FROM reviews GROUP BY listing_id) counts",
        )
        assert isinstance(most, int)
        assert most <= MAX_REVIEWS

    def test_reviews_for_a_listing_outside_the_snapshot_are_counted_not_stored(
        self, conn: psycopg.Connection[TupleRow], loaded: tuple[LoadReport, Snapshot]
    ) -> None:
        """London's file carries a few thousand; a reported number is checkable."""
        report, _ = loaded
        # Two for a listing that is not in the file, one for a rejected listing.
        assert report.reviews_without_listing == 3
        assert report.reviews_seen == len(default_reviews())
        assert scalar(conn, "SELECT count(*) FROM reviews") == 3

    def test_a_listing_leaving_the_snapshot_takes_its_reviews_with_it(
        self, conn: psycopg.Connection[TupleRow], loaded: tuple[LoadReport, Snapshot]
    ) -> None:
        """Reviews exist to cite a listing; an orphan is one nothing can show."""
        _, snapshot = loaded
        snapshot.write(
            [row for row in default_listings() if row["id"] != str(CANAL)], default_reviews()
        )

        load(conn, snapshot)

        assert (
            scalar(conn, "SELECT count(*) FROM listings WHERE source_listing_id = %s", CANAL) == 0
        )
        # Only the room's single review is left; the studio's two are gone.
        assert scalar(conn, "SELECT count(*) FROM reviews") == 1


class TestRejectedRows:
    def test_a_listing_missing_a_not_null_column_is_rejected_and_reported(
        self, conn: psycopg.Connection[TupleRow], loaded: tuple[LoadReport, Snapshot]
    ) -> None:
        report, _ = loaded

        assert report.listings_rejected == 1
        assert report.listing_rejections == (("minimum_nights", 1),)
        assert (
            scalar(conn, "SELECT count(*) FROM listings WHERE source_listing_id = %s", UNUSABLE)
            == 0
        )

    def test_a_file_of_nothing_but_bad_rows_does_not_empty_the_database(
        self, conn: psycopg.Connection[TupleRow], loaded: tuple[LoadReport, Snapshot]
    ) -> None:
        """A failure is never an empty result. The previous load must survive it."""
        report, snapshot = loaded
        snapshot.write([listing(source_id, minimum_nights="") for source_id in FILLER_IDS], [])

        with pytest.raises(LoadError) as caught:
            load(conn, snapshot)

        assert "minimum_nights" in str(caught.value)
        assert scalar(conn, "SELECT count(*) FROM listings") == report.listings_loaded

    def test_a_renamed_column_stops_the_load_rather_than_rejecting_every_row(
        self, conn: psycopg.Connection[TupleRow], loaded: tuple[LoadReport, Snapshot]
    ) -> None:
        report, snapshot = loaded
        renamed = [
            {key: value for key, value in row.items() if key != "price"} | {"cost": "$1"}
            for row in default_listings()
        ]
        _write_csv(
            snapshot.listings_csv,
            (*(column for column in LISTING_HEADER if column != "price"), "cost"),
            renamed,
        )

        with pytest.raises(LoadError) as caught:
            load(conn, snapshot)

        assert "price" in str(caught.value)
        assert scalar(conn, "SELECT count(*) FROM listings") == report.listings_loaded

    def test_a_missing_file_says_so(
        self, conn: psycopg.Connection[TupleRow], schema: None, tmp_path: Path
    ) -> None:
        missing = Snapshot(tmp_path / "nowhere.csv.gz", tmp_path / "also-nowhere.csv.gz")
        with pytest.raises(LoadError) as caught:
            load(conn, missing)
        assert "nowhere.csv.gz" in str(caught.value)


class TestReloading:
    def test_reloading_the_same_snapshot_changes_nothing(
        self, conn: psycopg.Connection[TupleRow], loaded: tuple[LoadReport, Snapshot]
    ) -> None:
        first, snapshot = loaded
        before = conn.execute(
            "SELECT id, source_listing_id FROM listings ORDER BY source_listing_id"
        ).fetchall()

        second = load(conn, snapshot)

        assert second.listings_loaded == first.listings_loaded
        assert second.reviews_kept == first.reviews_kept
        assert second.listings_removed == 0
        # The generated ids are stable: reviews and, later, relevance labels
        # reference them.
        assert (
            conn.execute(
                "SELECT id, source_listing_id FROM listings ORDER BY source_listing_id"
            ).fetchall()
            == before
        )
        assert scalar(conn, "SELECT count(*) FROM data_snapshot") == 1

    def test_a_changed_listing_is_updated_in_place(
        self, conn: psycopg.Connection[TupleRow], loaded: tuple[LoadReport, Snapshot]
    ) -> None:
        _, snapshot = loaded
        listing_id = scalar(conn, "SELECT id FROM listings WHERE source_listing_id = %s", PARK_ROOM)

        updated = [
            row | ({"price": "$95.00"} if row["id"] == str(PARK_ROOM) else {})
            for row in default_listings()
        ]
        snapshot.write(updated, default_reviews())
        load(conn, snapshot)

        assert scalar(
            conn, "SELECT price_gbp FROM listings WHERE source_listing_id = %s", PARK_ROOM
        ) == pytest.approx(95.0)
        assert scalar(conn, "SELECT id FROM listings WHERE source_listing_id = %s", PARK_ROOM) == (
            listing_id
        )

    def test_a_listing_that_left_the_snapshot_is_removed(
        self, conn: psycopg.Connection[TupleRow], loaded: tuple[LoadReport, Snapshot]
    ) -> None:
        """The database says what the file says, or the counts stop meaning anything."""
        first, snapshot = loaded
        snapshot.write(
            [row for row in default_listings() if row["id"] != str(LIGHTHOUSE)], default_reviews()
        )

        second = load(conn, snapshot)

        assert second.listings_removed == 1
        assert second.listings_loaded == first.listings_loaded - 1
        assert (
            scalar(conn, "SELECT count(*) FROM listings WHERE source_listing_id = %s", LIGHTHOUSE)
            == 0
        )

    def test_an_embedding_survives_a_reload_that_changed_nothing(
        self, conn: psycopg.Connection[TupleRow], loaded: tuple[LoadReport, Snapshot]
    ) -> None:
        """Embedding is the expensive step; an idempotent reload must not redo it."""
        _, snapshot = loaded
        embed(conn, CANAL)

        again = load(conn, snapshot)

        assert again.documents_changed == 0
        assert scalar(
            conn,
            "SELECT embedding IS NOT NULL FROM listings WHERE source_listing_id = %s",
            CANAL,
        )

    def test_a_reload_fills_in_a_longest_stay_the_database_did_not_have(
        self, conn: psycopg.Connection[TupleRow], loaded: tuple[LoadReport, Snapshot]
    ) -> None:
        conn.execute("UPDATE listings SET maximum_nights = NULL")

        load(conn, loaded[1])

        assert longest_stays(conn) == {CANAL: 7, PARK_ROOM: 365, LIGHTHOUSE: None}

    def test_an_embedding_is_dropped_when_the_document_it_was_built_from_changed(
        self, conn: psycopg.Connection[TupleRow], loaded: tuple[LoadReport, Snapshot]
    ) -> None:
        """A stale embedding is worse than none: nothing downstream can tell."""
        _, snapshot = loaded
        embed(conn, CANAL)
        embed(conn, LIGHTHOUSE)

        renamed = [
            row | ({"name": "Canalside studio, refurbished"} if row["id"] == str(CANAL) else {})
            for row in default_listings()
        ]
        snapshot.write(renamed, default_reviews())
        report = load(conn, snapshot)

        doc_text, stale = conn.execute(
            "SELECT doc_text, embedding IS NULL FROM listings WHERE source_listing_id = %s",
            (CANAL,),
        ).fetchone() or (None, None)
        assert stale is True
        # Rebuilt from the new name in the same load, ready for the embed step.
        assert str(doc_text).startswith("Canalside studio, refurbished\n")
        # The listing that did not change keeps its embedding.
        assert report.documents_changed == 1
        assert scalar(
            conn,
            "SELECT embedding IS NOT NULL FROM listings WHERE source_listing_id = %s",
            LIGHTHOUSE,
        )

    def test_every_loaded_listing_has_its_document(
        self, conn: psycopg.Connection[TupleRow], loaded: tuple[LoadReport, Snapshot]
    ) -> None:
        """A NULL document is a listing the embed step would silently never index."""
        report, _ = loaded
        assert scalar(conn, "SELECT count(*) FROM listings WHERE doc_text IS NULL") == 0
        assert scalar(conn, "SELECT count(*) FROM listings") == report.listings_loaded

    def test_the_stored_document_is_the_template_applied_to_the_stored_rows(
        self, conn: psycopg.Connection[TupleRow], loaded: tuple[LoadReport, Snapshot]
    ) -> None:
        """Newest reviews first, within the load's cap, under the listing's own text."""
        document = str(
            scalar(conn, "SELECT doc_text FROM listings WHERE source_listing_id = %s", CANAL)
        )
        assert document == (
            "Canalside studio\n"
            "Entire rental unit (Entire home/apt) in Hackney.\n"
            "Quiet, two minutes from the water.\n"
            "Amenities: Dedicated workspace.\n"
            "Guest reviews:\n"
            "Most recent.\n"
            "Second most recent."
        )

    def test_a_name_in_a_review_is_scrubbed_from_the_document_but_kept_in_the_review(
        self, conn: psycopg.Connection[TupleRow], loaded: tuple[LoadReport, Snapshot]
    ) -> None:
        """Removed before embedding; the stored review stays citable until display."""
        document = str(
            scalar(conn, "SELECT doc_text FROM listings WHERE source_listing_id = %s", PARK_ROOM)
        )
        assert NAME_INSIDE_A_REVIEW not in document
        assert f"{NAME_PLACEHOLDER} was a wonderful host." in document
        stored = scalar(
            conn,
            "SELECT r.comments FROM reviews r JOIN listings l ON l.id = r.listing_id "
            "WHERE l.source_listing_id = %s",
            PARK_ROOM,
        )
        assert NAME_INSIDE_A_REVIEW in str(stored)

    def test_a_listing_change_that_leaves_the_document_alone_keeps_the_embedding(
        self, conn: psycopg.Connection[TupleRow], loaded: tuple[LoadReport, Snapshot]
    ) -> None:
        """Re-embedding costs time; only a change to the embedded text justifies it.

        A new near-universal amenity is an input to the document that does not
        change it, so the listing row changes and the document does not.
        """
        _, snapshot = loaded
        embed(conn, CANAL)
        listings = [
            row
            | (
                {"amenities": '["Wifi", "Kitchen", "Dedicated workspace", "Hangers"]'}
                if row["id"] == str(CANAL)
                else {}
            )
            for row in default_listings()
        ]
        snapshot.write(listings, default_reviews())
        report = load(conn, snapshot)

        assert report.documents_changed == 0
        assert scalar(
            conn,
            "SELECT embedding IS NOT NULL FROM listings WHERE source_listing_id = %s",
            CANAL,
        )

    def test_a_new_review_invalidates_the_embedding(
        self, conn: psycopg.Connection[TupleRow], loaded: tuple[LoadReport, Snapshot]
    ) -> None:
        """Reviews feed the document, and they are replaced on every load.

        The listing row is unchanged, so the upsert has no reason to touch the
        embedding -- the document rebuild is what notices the text moved.
        """
        _, snapshot = loaded
        embed(conn, CANAL)

        reviews = [*default_reviews(), review(CANAL, "2025-07-01", "Newest of all.")]
        snapshot.write(default_listings(), reviews)
        load(conn, snapshot)

        doc_text, stale = conn.execute(
            "SELECT doc_text, embedding IS NULL FROM listings WHERE source_listing_id = %s",
            (CANAL,),
        ).fetchone() or (None, None)
        assert stale is True
        assert "Guest reviews:\nNewest of all.\nMost recent." in str(doc_text)

    def test_show_doc_reads_what_the_load_stored(
        self, conn: psycopg.Connection[TupleRow], loaded: tuple[LoadReport, Snapshot]
    ) -> None:
        listing_id = int(
            str(scalar(conn, "SELECT id FROM listings WHERE source_listing_id = %s", CANAL))
        )
        document = read_document(conn, listing_id)
        assert document is not None
        assert document.built == document.stored
        assert [review.comments for review in document.reviews] == [
            "Most recent.",
            "Second most recent.",
        ]
        assert read_document(conn, -1) is None

    def test_rebuilding_the_documents_twice_writes_nothing_the_second_time(
        self, conn: psycopg.Connection[TupleRow], loaded: tuple[LoadReport, Snapshot]
    ) -> None:
        """`scout data docs` on a current database must not clear any embedding."""
        embed(conn, CANAL)
        report = write_documents(conn)
        assert report.changed == 0
        assert report.listings == loaded[0].listings_loaded
        assert scalar(
            conn,
            "SELECT embedding IS NOT NULL FROM listings WHERE source_listing_id = %s",
            CANAL,
        )

    def test_a_failure_partway_through_writes_no_document_at_all(
        self,
        conn: psycopg.Connection[TupleRow],
        loaded: tuple[LoadReport, Snapshot],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Half-rewritten documents, with half the embeddings cleared, are worse than none.

        A batch one short of the whole table, so the last listing is left for
        the trailing write after the read loop, and a trigger refuses exactly
        that one: the first batch has already been flushed when the failure
        comes, so only the transaction stands between it and the database. The
        connection is autocommit, which is the case where `write_documents` has
        to supply the transaction itself; inside the load and `scout data docs`
        it runs as a savepoint in theirs.
        """
        listings = int(str(scalar(conn, "SELECT count(*) FROM listings")))
        monkeypatch.setattr(document_module, "_WRITE_BATCH", listings - 1)
        conn.execute("UPDATE listings SET doc_text = NULL")
        conn.execute(
            """
            CREATE FUNCTION refuse_last_document() RETURNS trigger LANGUAGE plpgsql AS $$
            BEGIN
                IF NEW.id = (SELECT max(id) FROM listings) THEN
                    RAISE EXCEPTION 'refused for the test';
                END IF;
                RETURN NEW;
            END $$
            """
        )
        conn.execute(
            "CREATE TRIGGER refuse_last_document BEFORE UPDATE OF doc_text ON listings "
            "FOR EACH ROW EXECUTE FUNCTION refuse_last_document()"
        )
        try:
            with pytest.raises(DocumentError, match="refused for the test"):
                write_documents(conn)
        finally:
            conn.execute("DROP TRIGGER refuse_last_document ON listings")
            conn.execute("DROP FUNCTION refuse_last_document()")

        assert scalar(conn, "SELECT count(*) FROM listings WHERE doc_text IS NOT NULL") == 0

    def test_a_cleared_document_is_rebuilt_by_the_standalone_command(
        self, conn: psycopg.Connection[TupleRow], loaded: tuple[LoadReport, Snapshot]
    ) -> None:
        """A database loaded before the template existed holds only NULLs."""
        conn.execute("UPDATE listings SET doc_text = NULL")
        report = write_documents(conn)
        assert report.changed == loaded[0].listings_loaded
        assert scalar(conn, "SELECT count(*) FROM listings WHERE doc_text IS NULL") == 0

    def test_the_load_derives_the_indexed_amenity_columns(
        self, conn: psycopg.Connection[TupleRow], loaded: tuple[LoadReport, Snapshot]
    ) -> None:
        """A loaded listing's amenity booleans are set, not left at their default.

        The upsert does not write them -- an inserted row would take the column
        default and an updated row would keep the flags from the list it used to
        have -- so the load derives them from the array in the same transaction.
        A false here looks exactly like a listing that does not have the amenity.
        """
        assert (
            scalar(
                conn,
                "SELECT has_dedicated_workspace FROM listings WHERE source_listing_id = %s",
                CANAL,
            )
            is True
        )
        assert (
            scalar(
                conn,
                "SELECT has_dedicated_workspace FROM listings WHERE source_listing_id = %s",
                PARK_ROOM,
            )
            is False
        )

    def test_the_load_says_which_amenity_columns_no_spelling_names(
        self,
        conn: psycopg.Connection[TupleRow],
        snapshot: Snapshot,
        schema: None,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A filterable column nothing can offer a model is said out loud.

        The synthetic snapshot names one indexed amenity and spells none of the
        others, so most columns end up filterable and nameless. That is not an
        error -- a snapshot with no cribs in it may offer no crib -- but the load
        has to report it, or the gap is visible only to whoever counts the names
        in a grounding block.
        """
        snapshot.write(default_listings(), default_reviews())
        with caplog.at_level(logging.WARNING, logger="scout.data.load"):
            load(conn, snapshot)

        warnings = [
            record.getMessage()
            for record in caplog.records
            if "no loaded amenity names" in record.getMessage()
        ]
        assert len(warnings) == 1, caplog.text
        # Named individually, not counted: "11 columns" would not say which.
        assert "has_crib" in warnings[0]
        assert "has_elevator" in warnings[0]
        # The one the fixture does name must not be in the list.
        assert "has_dedicated_workspace" not in warnings[0]

    def test_the_amenity_indexing_decision_is_restored_by_a_reload(
        self, conn: psycopg.Connection[TupleRow], loaded: tuple[LoadReport, Snapshot]
    ) -> None:
        """Which column filters an amenity is derived, so a reload cannot lose it.

        It is also the loader's job to put it back: the lookup table is where
        the retrieval layer reads the amenity-to-column mapping from, and a
        reload that left it cleared would silently turn every amenity filter
        into an array post-filter.
        """
        _, snapshot = loaded
        # Both, because a canonical spelling of no column is a state the schema
        # refuses -- which is the point of the constraint.
        conn.execute("UPDATE amenities SET indexed_column = NULL, is_canonical = false")

        load(conn, snapshot)

        assert (
            scalar(
                conn,
                "SELECT indexed_column FROM amenities WHERE name = %s",
                "Dedicated workspace",
            )
            == "has_dedicated_workspace"
        )
        assert (
            scalar(
                conn, "SELECT is_canonical FROM amenities WHERE name = %s", "Dedicated workspace"
            )
            is True
        )
        # In 97% of listings and deliberately not indexed, so a reload must not
        # start claiming it has a column.
        assert scalar(conn, "SELECT indexed_column FROM amenities WHERE name = 'Wifi'") is None


class TestFillingInTheLongestStays:
    """`scripts/fill_longest_stays.py`, on a database loaded before the column was."""

    WRITTEN: ClassVar[dict[int, int | None]] = {CANAL: 7, PARK_ROOM: 365, LIGHTHOUSE: None}

    @pytest.fixture
    def before(
        self, conn: psycopg.Connection[TupleRow], loaded: tuple[LoadReport, Snapshot]
    ) -> Iterator[Snapshot]:
        """Loaded, with stand-ins for the embeddings and the two indexes, and no stay stored."""
        conn.execute("UPDATE listings SET maximum_nights = NULL")
        conn.execute("UPDATE listings SET embedding = ARRAY[0.1, id]::real[]::brindle_vector")
        self._drop_indexes(conn)
        self._build_indexes(conn, TEST_SCHEMA)
        yield loaded[1]
        self._drop_indexes(conn)

    @staticmethod
    def _build_indexes(conn: psycopg.Connection[TupleRow], schema: str) -> None:
        for index in INDEXES:
            conn.execute(
                sql.SQL("CREATE INDEX {} ON {} (id)").format(
                    sql.Identifier(index), sql.Identifier(schema, "listings")
                )
            )

    @staticmethod
    def _drop_indexes(conn: psycopg.Connection[TupleRow]) -> None:
        """In this schema only: `public` is on the path too, and may hold the real ones."""
        for index in INDEXES:
            name = sql.Identifier(TEST_SCHEMA, index)
            conn.execute(sql.SQL("DROP INDEX IF EXISTS {}").format(name))

    @staticmethod
    def _everything_else(conn: psycopg.Connection[TupleRow]) -> list[TupleRow]:
        """Every column of every listing but the one that is filled in."""
        return conn.execute(
            "SELECT to_jsonb(l) - 'maximum_nights' - 'embedding', l.embedding::real[] "
            "FROM listings l ORDER BY id"
        ).fetchall()

    @staticmethod
    def _indexes_there(conn: psycopg.Connection[TupleRow], schema: str = TEST_SCHEMA) -> object:
        return scalar(
            conn,
            "SELECT count(*) FROM pg_indexes WHERE schemaname = %s AND indexname = ANY(%s)",
            schema,
            list(INDEXES),
        )

    def _fill(
        self, conn: psycopg.Connection[TupleRow], snapshot: Snapshot, **changed: Any
    ) -> Filled:
        asked = {"snapshot_date": SNAPSHOT_DATE, "write": True, **changed}
        return fill(conn, snapshot.listings_csv, **asked)

    def test_it_writes_that_column_and_no_other_and_drops_the_indexes(
        self, conn: psycopg.Connection[TupleRow], before: Snapshot
    ) -> None:
        rest = self._everything_else(conn)
        listings = len(default_listings()) - 1

        found = self._fill(conn, before)

        # The lighthouse states none, so there is nothing to write for it.
        assert found == Filled(listings=listings, to_fill=listings - 1)
        assert longest_stays(conn) == self.WRITTEN
        assert self._everything_else(conn) == rest
        assert self._indexes_there(conn) == 0

    def test_a_second_run_finds_nothing_to_do_and_leaves_the_indexes(
        self, conn: psycopg.Connection[TupleRow], before: Snapshot
    ) -> None:
        self._fill(conn, before)
        self._build_indexes(conn, TEST_SCHEMA)

        assert self._fill(conn, before).to_fill == 0
        assert self._indexes_there(conn) == 2

    def test_it_never_touches_an_index_outside_its_own_schema(
        self, conn: psycopg.Connection[TupleRow], before: Snapshot
    ) -> None:
        """`DROP INDEX IF EXISTS` walks the search path, and `public` is on this one. With none
        of its own left to find, a bare name would drop the real ones."""
        self._drop_indexes(conn)
        decoy = "scout_fill_decoy"
        drop = sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(decoy))
        path = sql.SQL("SET search_path TO {}, {}, public")
        mine = sql.Identifier(TEST_SCHEMA)
        conn.execute(drop)
        conn.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(decoy)))
        try:
            conn.execute(
                sql.SQL("CREATE TABLE {} (id int4)").format(sql.Identifier(decoy, "listings"))
            )
            self._build_indexes(conn, decoy)
            conn.execute(path.format(mine, sql.Identifier(decoy)))

            assert self._fill(conn, before).to_fill
            assert self._indexes_there(conn, decoy) == 2
        finally:
            conn.execute(sql.SQL("SET search_path TO {}, public").format(mine))
            conn.execute(drop)

    def test_it_gives_up_on_a_lock_somebody_else_holds(
        self,
        conn: psycopg.Connection[TupleRow],
        before: Snapshot,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Every later reader would queue behind it. The statement timeout is this test's own, so
        that waiting for ever fails it rather than hanging it."""
        monkeypatch.setattr(fill_longest_stays, "LOCK_TIMEOUT", "100ms")
        with psycopg.connect(get_settings().database_url) as reader:
            reader.execute(
                sql.SQL("SELECT 1 FROM {} LIMIT 1").format(sql.Identifier(TEST_SCHEMA, "listings"))
            )
            conn.execute("SET statement_timeout = '3s'")
            try:
                with pytest.raises(psycopg.errors.LockNotAvailable):
                    self._fill(conn, before)
            finally:
                conn.execute("RESET statement_timeout")
            reader.rollback()

        assert set(longest_stays(conn).values()) == {None}
        assert self._indexes_there(conn) == 2

    def test_a_longest_stay_nobody_can_read_stays_unknown_as_a_load_leaves_it(
        self, conn: psycopg.Connection[TupleRow], before: Snapshot
    ) -> None:
        rows = [
            row | ({"maximum_nights": "9999999999"} if row["id"] == str(CANAL) else {})
            for row in default_listings()
        ]
        before.write(rows, default_reviews())

        self._fill(conn, before)

        assert longest_stays(conn) == {CANAL: None, PARK_ROOM: 365, LIGHTHOUSE: None}

    def test_without_write_it_only_counts(
        self, conn: psycopg.Connection[TupleRow], before: Snapshot
    ) -> None:
        assert self._fill(conn, before, write=False).to_fill == len(default_listings()) - 2
        assert set(longest_stays(conn).values()) == {None}
        assert self._indexes_there(conn) == 2

    def test_another_snapshot_s_file_changes_nothing(
        self, conn: psycopg.Connection[TupleRow], before: Snapshot
    ) -> None:
        with pytest.raises(LoadError, match="listing ids differ"):
            self._fill(conn, before, snapshot_date=date(2026, 9, 1))
        before.write(default_listings()[1:], default_reviews())
        with pytest.raises(LoadError, match=r"^1 of \d+ listings are not in"):
            self._fill(conn, before)
        before.write([*default_listings(), listing(CANAL)], default_reviews())
        with pytest.raises(psycopg.errors.UniqueViolation):
            self._fill(conn, before)

        assert set(longest_stays(conn).values()) == {None}
        assert self._indexes_there(conn) == 2


class TestSnapshotsThatWouldOtherwiseKillTheLoad:
    """Shapes London does not have, which a reload or another city may.

    Each of these used to take the whole load down over a single row.
    """

    def test_a_listing_id_that_repeats_does_not_abort_the_load(
        self, conn: psycopg.Connection[TupleRow], loaded: tuple[LoadReport, Snapshot]
    ) -> None:
        """The first occurrence wins, and the repeat is counted."""
        first, snapshot = loaded
        listings = default_listings()
        repeat = listing(CANAL, name="Canalside studio, listed twice", price="$99.00")
        snapshot.write([*listings, repeat], default_reviews())

        second = load(conn, snapshot)

        assert second.listings_duplicated == 1
        assert second.listings_loaded == first.listings_loaded
        assert scalar(conn, "SELECT name FROM listings WHERE source_listing_id = %s", CANAL) == (
            "Canalside studio"
        )

    def test_a_listing_that_became_unusable_keeps_its_row(
        self, conn: psycopg.Connection[TupleRow], loaded: tuple[LoadReport, Snapshot]
    ) -> None:
        """Rejected is not the same as departed.

        Its generated id is referenced by reviews and, later, by relevance
        labels; dropping it because one field went blank would cost more than
        the stale attribute it saves.
        """
        first, snapshot = loaded
        listing_id = scalar(conn, "SELECT id FROM listings WHERE source_listing_id = %s", PARK_ROOM)

        broken = [
            row | ({"minimum_nights": ""} if row["id"] == str(PARK_ROOM) else {})
            for row in default_listings()
        ]
        snapshot.write(broken, default_reviews())
        second = load(conn, snapshot)

        assert second.listings_rejected == 2
        assert second.listings_removed == 0
        assert scalar(conn, "SELECT id FROM listings WHERE source_listing_id = %s", PARK_ROOM) == (
            listing_id
        )
        assert second.listings_loaded == first.listings_loaded - 1

    def test_a_value_no_column_can_hold_costs_one_row_not_the_load(
        self, conn: psycopg.Connection[TupleRow], loaded: tuple[LoadReport, Snapshot]
    ) -> None:
        """A NUL byte and an out-of-range integer both used to abort the COPY."""
        first, snapshot = loaded
        listings = [
            *default_listings(),
            listing(5001, name="Studio with a \x00 in its name"),
            listing(5002, bedrooms="40000"),
        ]
        snapshot.write(listings, default_reviews())

        second = load(conn, snapshot)

        assert second.listings_loaded == first.listings_loaded
        assert second.listings_rejected == 3
        assert dict(second.listing_rejections) == {"minimum_nights": 1, "name": 1, "bedrooms": 1}

    def test_a_longest_stay_nobody_can_read_costs_no_listing_and_is_counted(
        self, conn: psycopg.Connection[TupleRow], loaded: tuple[LoadReport, Snapshot]
    ) -> None:
        """Such as one too large for the column. Unknown is not a refusal."""
        first, snapshot = loaded
        unread = {str(CANAL): "9999999999", str(PARK_ROOM): "0"}
        rows = [
            row | {"maximum_nights": unread.get(row["id"], row["maximum_nights"])}
            for row in default_listings()
        ]
        snapshot.write(rows, default_reviews())

        second = load(conn, snapshot)

        assert second.listings_loaded == first.listings_loaded
        assert second.longest_stays_unread == 2
        assert longest_stays(conn) == {CANAL: None, PARK_ROOM: None, LIGHTHOUSE: None}

    def test_a_truncated_download_is_a_load_error_not_a_traceback(
        self, conn: psycopg.Connection[TupleRow], loaded: tuple[LoadReport, Snapshot]
    ) -> None:
        """Half a gzip raises EOFError, which is not an OSError."""
        report, snapshot = loaded
        whole = snapshot.reviews_csv.read_bytes()
        snapshot.reviews_csv.write_bytes(whole[: len(whole) // 2])

        with pytest.raises(LoadError) as caught:
            load(conn, snapshot)

        assert str(snapshot.reviews_csv) in str(caught.value)
        assert scalar(conn, "SELECT count(*) FROM listings") == report.listings_loaded
        assert scalar(conn, "SELECT count(*) FROM reviews") == report.reviews_kept


class TestPrivacy:
    """docs/DATA.md section 4, checked against the values rather than the columns.

    Every fixture row carries a host name, a host id, and a reviewer name. A
    column-name check would miss a loader that wrote a name into `description`;
    this looks for the strings themselves.
    """

    @pytest.mark.parametrize("name", [HOST_NAME, REVIEWER_NAME, str(500_000 + CANAL)])
    def test_no_personal_value_from_the_file_reaches_any_table(
        self,
        conn: psycopg.Connection[TupleRow],
        loaded: tuple[LoadReport, Snapshot],
        name: str,
    ) -> None:
        pattern = f"%{name}%"
        in_listings = scalar(
            conn,
            "SELECT count(*) FROM listings WHERE name LIKE %s "
            "OR coalesce(description, '') LIKE %s "
            "OR array_to_string(amenities, ' ') LIKE %s "
            "OR coalesce(doc_text, '') LIKE %s",
            pattern,
            pattern,
            pattern,
            pattern,
        )
        assert in_listings == 0, f"{name} reached listings"
        assert scalar(conn, "SELECT count(*) FROM reviews WHERE comments LIKE %s", pattern) == 0, (
            f"{name} reached reviews"
        )

    def test_a_name_inside_a_review_body_is_still_there(
        self, conn: psycopg.Connection[TupleRow], loaded: tuple[LoadReport, Snapshot]
    ) -> None:
        """Stored raw on purpose, and this test exists so that stays deliberate.

        Guests write names into reviews constantly. Removing them is one tested
        scrubbing function that runs before the text is embedded or shown, not
        something this load does quietly on its way past -- a review rewritten
        here could never be checked against the source again.
        """
        stored = scalar(
            conn,
            "SELECT count(*) FROM reviews WHERE comments LIKE %s",
            f"%{NAME_INSIDE_A_REVIEW}%",
        )
        assert stored == 1
