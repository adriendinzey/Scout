"""Relevance labels and the labelling session, with no terminal and no database.

What matters is what a wrong label file would do to a published number: labels
for other words or another snapshot, an unjudged listing read as irrelevant, an
answer lost, or a judge who can see the ranking being scored.
"""

from __future__ import annotations

import errno
import fcntl
import json
import traceback
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Final

import pytest

from scout.evaluation.labeling import (
    AFTER_THE_LAST,
    Answer,
    judge_query,
    judging_order,
    render_listing,
)
from scout.evaluation.labels import (
    LabelError,
    QueryLabels,
    Snapshot,
    label_path,
    load_labels,
    only_session,
    save_labels,
    unclaimed_labels,
)
from scout.evaluation.queries import EvalQuery
from scout.retrieval.search import Candidate
from scout.retrieval.vocabulary import NamedFilters
from scout.tools.detail import ListingDetail, ReviewExcerpt, ReviewsResult
from tests.unit.tool_fakes import candidate

LONDON: Final = Snapshot(city="London", released=date(2026, 6, 19))
NOW: Final = datetime(2026, 12, 24, 9, 0, tzinfo=UTC)
QUERY: Final = EvalQuery(
    slug="quiet-place", text="A quiet place", kinds=("character",), semantic_query="quiet place"
)
CANDIDATES: Final = tuple(candidate(n, distance=n / 100) for n in range(1, 7))


def no_labels() -> QueryLabels:
    return QueryLabels(
        slug=QUERY.slug, text=QUERY.text, city=LONDON.city, snapshot_date=LONDON.released
    )


# --- The file -------------------------------------------------------------------


class TestALabelFile:
    def test_what_was_saved_is_what_loads(self, tmp_path: Path) -> None:
        labels = (
            no_labels()
            .judge(11, relevant=True, by="person", at=NOW)
            .judge(12, relevant=False, by="person", at=NOW)
        )
        save_labels(tmp_path, labels)
        assert load_labels(tmp_path, QUERY, LONDON) == labels

    def test_not_relevant_is_recorded_and_unjudged_is_neither(self) -> None:
        labels = (
            no_labels()
            .judge(11, relevant=True, by="person", at=NOW)
            .judge(12, relevant=False, by="person", at=NOW)
        )
        assert labels.relevant == {11}
        assert labels.judged == {11, 12}

    def test_no_file_means_nothing_is_judged(self, tmp_path: Path) -> None:
        assert load_labels(tmp_path, QUERY, LONDON) == no_labels()

    def test_judging_again_replaces_the_first_judgement(self) -> None:
        labels = (
            no_labels()
            .judge(11, relevant=True, by="person", at=NOW)
            .judge(11, relevant=False, by="person", at=NOW)
        )
        assert labels.relevant == frozenset()
        assert len(labels.judgements) == 1

    def test_labels_for_other_words_are_refused(self, tmp_path: Path) -> None:
        save_labels(tmp_path, no_labels().judge(11, relevant=True, by="person", at=NOW))
        edited = QUERY.model_copy(update={"text": "A loud place"})
        with pytest.raises(LabelError, match="A quiet place"):
            load_labels(tmp_path, edited, LONDON)

    @pytest.mark.parametrize(
        "other",
        [
            Snapshot(city="London", released=date(2026, 9, 1)),
            Snapshot(city="Paris", released=LONDON.released),
        ],
    )
    def test_labels_from_another_snapshot_are_refused(
        self, tmp_path: Path, other: Snapshot
    ) -> None:
        """Listing ids are not stable between snapshots, so they would name other places."""
        save_labels(tmp_path, no_labels().judge(11, relevant=True, by="person", at=NOW))
        with pytest.raises(LabelError, match="2026-06-19 London") as refused:
            load_labels(tmp_path, QUERY, other)
        # The place it suggests has to be inside the ignored directory.
        assert str(tmp_path / other.released.isoformat()) in str(refused.value)

    def test_labels_that_cannot_be_read_are_an_error_and_never_no_labels(
        self, tmp_path: Path
    ) -> None:
        """Read as nothing judged, the session would ask again and overwrite them."""
        label_path(tmp_path, QUERY.slug).mkdir()
        with pytest.raises(LabelError, match="could not read"):
            load_labels(tmp_path, QUERY, LONDON)

    def test_a_corrected_filter_or_reference_text_keeps_the_judgements(
        self, tmp_path: Path
    ) -> None:
        labels = no_labels().judge(11, relevant=True, by="person", at=NOW)
        save_labels(tmp_path, labels)
        corrected = QUERY.model_copy(
            update={"semantic_query": "peaceful place", "filters": NamedFilters(max_price=90)}
        )
        assert load_labels(tmp_path, corrected, LONDON) == labels

    @pytest.mark.parametrize("body", ["", "{", "[]", '{"slug": "quiet-place"}'])
    def test_a_damaged_file_is_an_error_and_never_no_labels(
        self, tmp_path: Path, body: str
    ) -> None:
        label_path(tmp_path, QUERY.slug).write_text(body, encoding="utf-8")
        with pytest.raises(LabelError, match="not a label file"):
            load_labels(tmp_path, QUERY, LONDON)

    @pytest.mark.parametrize(
        "damage",
        [
            ("70000011,", '"70000011x",'),
            ('"judgements": [', '"judgements": {"70000011": true}, "was": ['),
            ('"relevant": true', '"relevant": true, "70000011": 1'),
            ('"relevant": true', '"relevant": '),
        ],
    )
    def test_the_error_never_quotes_a_listing_id(
        self, tmp_path: Path, damage: tuple[str, str]
    ) -> None:
        """An Airbnb id leads back to its host, and this message is printed."""
        save_labels(tmp_path, no_labels().judge(70000011, relevant=True, by="person", at=NOW))
        path = label_path(tmp_path, QUERY.slug)
        body = path.read_text(encoding="utf-8")
        assert damage[0] in body
        path.write_text(body.replace(*damage), encoding="utf-8")
        with pytest.raises(LabelError, match="not a label file") as refused:
            load_labels(tmp_path, QUERY, LONDON)
        assert "70000011" not in "".join(traceback.format_exception(refused.value))

    def test_a_listing_judged_both_ways_is_refused(self, tmp_path: Path) -> None:
        save_labels(tmp_path, no_labels().judge(11, relevant=True, by="person", at=NOW))
        path = label_path(tmp_path, QUERY.slug)
        body = json.loads(path.read_text(encoding="utf-8"))
        body["judgements"].append({**body["judgements"][0], "relevant": False})
        path.write_text(json.dumps(body), encoding="utf-8")
        with pytest.raises(LabelError, match="twice"):
            load_labels(tmp_path, QUERY, LONDON)

    def test_who_judged_is_kept_and_told_apart(self, tmp_path: Path) -> None:
        labels = (
            no_labels()
            .judge(11, relevant=True, by="person", at=NOW)
            .judge(12, relevant=True, by="claude", at=NOW)
        )
        save_labels(tmp_path, labels)
        loaded = load_labels(tmp_path, QUERY, LONDON)
        assert loaded.judged_by("person") == {11}
        assert loaded.judged_by("claude") == {12}
        assert loaded.relevant == {11, 12}

    def test_a_judgement_that_does_not_say_whose_it_is_is_refused(self, tmp_path: Path) -> None:
        """Read as a person's, it would claim more for a published number than is known."""
        save_labels(tmp_path, no_labels().judge(11, relevant=True, by="claude", at=NOW))
        path = label_path(tmp_path, QUERY.slug)
        body = json.loads(path.read_text(encoding="utf-8"))
        del body["judgements"][0]["judged_by"]
        path.write_text(json.dumps(body), encoding="utf-8")
        with pytest.raises(LabelError, match="judged_by: Field required"):
            load_labels(tmp_path, QUERY, LONDON)

    def test_a_file_from_before_the_judge_was_recorded_is_refused(self, tmp_path: Path) -> None:
        save_labels(tmp_path, no_labels())
        path = label_path(tmp_path, QUERY.slug)
        body = json.loads(path.read_text(encoding="utf-8"))
        path.write_text(json.dumps({**body, "version": 1}), encoding="utf-8")
        with pytest.raises(LabelError, match="another format"):
            load_labels(tmp_path, QUERY, LONDON)

    @pytest.mark.parametrize("judge", ["Claude", "someone", "", None])
    def test_a_judge_nobody_knows_is_refused(self, tmp_path: Path, judge: str | None) -> None:
        """Counted for neither judge, its listing would drop out of both totals."""
        save_labels(tmp_path, no_labels().judge(11, relevant=True, by="claude", at=NOW))
        path = label_path(tmp_path, QUERY.slug)
        body = json.loads(path.read_text(encoding="utf-8"))
        body["judgements"][0]["judged_by"] = judge
        path.write_text(json.dumps(body), encoding="utf-8")
        with pytest.raises(LabelError, match="judged_by"):
            load_labels(tmp_path, QUERY, LONDON)

    def test_claude_cannot_replace_what_a_person_judged(self) -> None:
        labels = no_labels().judge(11, relevant=True, by="person", at=NOW)
        with pytest.raises(LabelError, match="a person has judged"):
            labels.judge(11, relevant=False, by="claude", at=NOW)
        replaced = no_labels().judge(11, relevant=True, by="claude", at=NOW)
        assert replaced.judge(11, relevant=False, by="claude", at=NOW).relevant == frozenset()
        assert replaced.judge(11, relevant=False, by="person", at=NOW).judged_by("person") == {11}

    def test_a_file_no_query_owns_is_found(self, tmp_path: Path) -> None:
        """A renamed slug would otherwise look like a query nobody has judged."""
        assert unclaimed_labels(tmp_path / "nowhere", [QUERY]) == ()
        save_labels(tmp_path, no_labels())
        assert unclaimed_labels(tmp_path, [QUERY]) == ()
        renamed = QUERY.model_copy(update={"slug": "calm-place"})
        assert unclaimed_labels(tmp_path, [renamed]) == (label_path(tmp_path, QUERY.slug),)

    def test_the_directory_is_created_but_not_a_whole_path(self, tmp_path: Path) -> None:
        """A missing `eval/` means the wrong directory, where nothing ignores the file."""
        with only_session(tmp_path / "labels"):
            save_labels(tmp_path / "labels", no_labels())
        # Wherever it is, git leaves it alone: the files name listings by Airbnb id.
        assert (tmp_path / "labels" / ".gitignore").read_text(encoding="utf-8") == "*\n"
        with (
            pytest.raises(LabelError, match="repository root"),
            only_session(tmp_path / "eval" / "labels"),
        ):
            pass
        assert not (tmp_path / "eval").exists()

    @pytest.mark.parametrize("name", [".gitignore", "queries.toml"])
    def test_a_directory_with_other_files_in_it_is_refused_untouched(
        self, tmp_path: Path, name: str
    ) -> None:
        """`--labels .` must not rewrite the repository's ignore rules, or add some."""
        (tmp_path / name).write_text("/data/\n", encoding="utf-8")
        with pytest.raises(LabelError, match="a directory of their own"), only_session(tmp_path):
            pass
        assert [path.name for path in tmp_path.iterdir()] == [name]
        assert (tmp_path / name).read_text(encoding="utf-8") == "/data/\n"

    def test_a_second_session_is_refused_until_the_first_ends(self, tmp_path: Path) -> None:
        """Each rewrites a file whole from memory, so one would undo the other's answers."""
        with (
            only_session(tmp_path),
            pytest.raises(LabelError, match="another labelling session"),
            only_session(tmp_path),
        ):
            pass
        with only_session(tmp_path):
            pass

    def test_a_directory_that_cannot_be_locked_is_an_error_with_a_reason(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def unsupported(*args: object) -> None:
            raise OSError(errno.ENOLCK, "No locks available")

        monkeypatch.setattr(fcntl, "flock", unsupported)
        with pytest.raises(LabelError, match="No locks available"), only_session(tmp_path):
            pass

    def test_a_failed_write_leaves_the_earlier_file_whole(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        saved = no_labels().judge(11, relevant=True, by="person", at=NOW)
        save_labels(tmp_path, saved)

        def fail(self: Path, target: Path) -> Path:
            raise OSError("disk full")

        monkeypatch.setattr(Path, "replace", fail)
        with pytest.raises(LabelError, match="disk full"):
            save_labels(tmp_path, saved.judge(12, relevant=True, by="person", at=NOW))
        assert load_labels(tmp_path, QUERY, LONDON) == saved


# --- The session ----------------------------------------------------------------


class Session:
    """Runs a session on scripted answers, keeping what was shown and saved."""

    def __init__(self, *answers: Answer, labels: QueryLabels | None = None) -> None:
        self.answers = list(answers)
        self.shown: list[Candidate] = []
        self.positions: list[tuple[int, int]] = []
        self.saved: list[QueryLabels] = []
        self.labels, self.go_on = judge_query(
            QUERY,
            no_labels() if labels is None else labels,
            CANDIDATES,
            show=self._show,
            ask=self._ask,
            save=self.saved.append,
            now=lambda: NOW,
        )

    def _show(self, shown: Candidate, position: int, total: int) -> None:
        self.shown.append(shown)
        self.positions.append((position, total))

    def _ask(self, allowed: tuple[Answer, ...]) -> Answer:
        self.allowed = allowed
        answer = self.answers.pop(0)
        assert answer in allowed
        return answer


ORDER: Final = [c.source_listing_id for c in judging_order(QUERY.slug, CANDIDATES)]


class TestASession:
    def test_every_answer_is_saved_as_it_is_given(self) -> None:
        session = Session("relevant", "not_relevant", "quit")
        assert [len(labels.judgements) for labels in session.saved] == [1, 2]
        assert session.saved[-1] == session.labels
        assert session.labels.relevant == {ORDER[0]}
        assert session.labels.judged == set(ORDER[:2])
        assert not session.go_on

    def test_a_later_session_asks_only_about_what_is_left(self) -> None:
        first = Session("relevant", "not_relevant", "quit")
        second = Session(*["not_relevant"] * 4, "next_query", labels=first.labels)
        assert [c.source_listing_id for c in second.shown] == ORDER[2:]
        assert second.positions[0] == (1, 4)
        assert second.labels.judged == set(ORDER)
        assert second.go_on

    def test_a_skipped_listing_stays_unjudged(self) -> None:
        session = Session("skip", "relevant", "next_query")
        assert session.labels.judged == {ORDER[1]}
        assert session.go_on

    def test_undo_takes_back_the_last_answer_and_asks_again(self) -> None:
        session = Session("relevant", "undo", "not_relevant", "quit")
        assert [c.source_listing_id for c in session.shown] == [
            ORDER[0],
            ORDER[1],
            ORDER[0],
            ORDER[1],
        ]
        assert session.labels.relevant == frozenset()
        assert session.labels.judged == {ORDER[0]}

    def test_an_undone_answer_is_gone_from_the_file_too(self) -> None:
        session = Session("relevant", "undo", "quit")
        assert session.saved[-1].judgements == ()

    @pytest.mark.parametrize("count", [1, len(CANDIDATES)])
    def test_the_last_answer_to_a_query_can_be_taken_back(self, count: int) -> None:
        """It would otherwise be final the moment it was given, a slip included."""
        earlier = no_labels()
        for listing in ORDER[count:]:
            earlier = earlier.judge(listing, relevant=False, by="person", at=NOW)
        answers: list[Answer] = ["relevant"] * count
        session = Session(*answers, "undo", "not_relevant", "next_query", labels=earlier)
        assert session.allowed == AFTER_THE_LAST
        assert session.shown[-1].source_listing_id == ORDER[count - 1]
        assert session.labels.relevant == set(ORDER[: count - 1])
        assert session.labels.judged == set(ORDER)

    def test_an_answer_is_recorded_as_a_persons(self) -> None:
        session = Session("relevant", "not_relevant", "quit")
        assert session.labels.judged_by("person") == set(ORDER[:2])

    def test_what_claude_judged_is_neither_asked_about_nor_replaced(self) -> None:
        earlier = no_labels().judge(ORDER[0], relevant=True, by="claude", at=NOW)
        session = Session("not_relevant", "undo", "undo", "not_relevant", "quit", labels=earlier)
        assert ORDER[0] not in {c.source_listing_id for c in session.shown}
        assert session.labels.judged_by("claude") == {ORDER[0]}
        assert session.labels.relevant == {ORDER[0]}

    def test_a_query_with_nothing_left_asks_nothing(self) -> None:
        done = Session(*["relevant"] * len(CANDIDATES), "quit")
        assert not done.go_on
        again = Session(labels=done.labels)
        assert again.shown == []
        assert again.go_on

    def test_undo_with_nothing_to_undo_changes_nothing(self) -> None:
        session = Session("undo", "quit")
        assert session.saved == []
        assert [c.source_listing_id for c in session.shown] == [ORDER[0], ORDER[0]]

    def test_undo_never_reaches_an_earlier_sessions_answer(self) -> None:
        first = Session("relevant", "quit")
        second = Session("undo", "quit", labels=first.labels)
        assert second.labels == first.labels


def test_the_judging_order_is_fixed_and_is_not_the_ranking() -> None:
    assert judging_order(QUERY.slug, CANDIDATES) == judging_order(QUERY.slug, CANDIDATES[::-1])
    assert set(judging_order(QUERY.slug, CANDIDATES)) == set(CANDIDATES)
    ranked = [c.source_listing_id for c in CANDIDATES]
    assert ranked != ORDER
    assert ranked[::-1] != ORDER


# --- What a judge sees -------------------------------------------------------------


LISTING: Final = ListingDetail(
    id=7,
    name="Snug loft",
    neighbourhood="Hackney",
    room_type="Entire home/apt",
    property_type="Entire loft",
    price_gbp=1250.0,
    accommodates=2,
    bedrooms=1,
    beds=None,
    bathrooms=1.5,
    minimum_nights=2,
    maximum_nights=365,
    rating=4.8,
    location_score=4.9,
    cleanliness_score=None,
    number_of_reviews=1,
    instant_bookable=None,
    host_is_superhost=True,
    amenities=("Crib", "Wifi"),
)
NO_REVIEWS: Final = ReviewsResult(listing_id=7, stored=0, reviews=())


def test_a_listing_shows_what_a_guest_would_weigh() -> None:
    reviews = ReviewsResult(
        listing_id=7, stored=1, reviews=(ReviewExcerpt(date(2026, 5, 2), "Very quiet."),)
    )
    assert render_listing(LISTING, reviews).splitlines() == [
        "Snug loft",
        "Entire loft (Entire home/apt) in Hackney",
        "£1,250 a night · sleeps 2 · 1 bedroom · beds unknown · 1.5 bathrooms · minimum 2 nights",
        "rated 4.8 · location 4.9 · 1 review · superhost",
        "Amenities: Crib, Wifi",
        "May 2026: Very quiet.",
    ]


def test_a_value_nobody_published_is_unknown_and_not_zero() -> None:
    bare = ListingDetail(
        **{
            **{name: getattr(LISTING, name) for name in ListingDetail.__dataclass_fields__},
            "price_gbp": None,
            "bedrooms": None,
            "bathrooms": None,
            "rating": None,
            "host_is_superhost": None,
            "amenities": (),
        }
    )
    text = render_listing(bare, NO_REVIEWS)
    for expected in (
        "no price published",
        "bedrooms unknown",
        "bathrooms unknown",
        "no rating",
        "Amenities: none listed",
        "No review text.",
    ):
        assert expected in text
    assert "superhost" not in text


def test_host_written_text_cannot_drive_the_terminal() -> None:
    hostile = ListingDetail(
        **{
            **{name: getattr(LISTING, name) for name in ListingDetail.__dataclass_fields__},
            "name": "Snug\x1b[2J\x07 loft \u202e£1",
            "property_type": "Loft\x1b[2J",
            "room_type": "Entire\u202e",
            "neighbourhood": "Hackney\x07",
            "amenities": ("Crib\x1b]0;x\x07",),
        }
    )
    reviews = ReviewsResult(
        listing_id=7, stored=1, reviews=(ReviewExcerpt(date(2026, 5, 2), "ok\x1b[31m"),)
    )
    text = render_listing(hostile, reviews)
    assert not [char for char in text if not char.isprintable() and char != "\n"]
