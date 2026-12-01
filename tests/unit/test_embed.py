"""The pure half of the embed step: the vector checks, progress, and the lazy import.

No test here loads a model. The encoder is a fake, and the one test that runs
the real import path does so in a subprocess that only checks what got imported.
The database half -- batching, commit-per-batch, resuming -- is in
`tests/integration/test_embed.py`.
"""

from __future__ import annotations

import math
import subprocess
import sys

import pytest

from scout.data import embed as embed_module
from scout.data.embed import (
    NORM_TOLERANCE,
    EmbeddingError,
    EmbedReport,
    Progress,
    check_vectors,
    format_duration,
    load_encoder,
)

DIMS = 4


def unit(*values: float) -> list[float]:
    norm = math.sqrt(sum(value * value for value in values))
    return [value / norm for value in values]


class TestCheckVectors:
    def test_unit_vectors_of_the_right_dimension_pass(self) -> None:
        vectors = [unit(1, 0, 0, 0), unit(1, 2, 3, 4)]
        assert check_vectors(vectors, expected=2, dims=DIMS) == vectors

    def test_the_result_is_plain_floats_whatever_the_encoder_returned(self) -> None:
        checked = check_vectors([(1, 0, 0, 0)], expected=1, dims=DIMS)
        assert checked == [[1.0, 0.0, 0.0, 0.0]]
        assert all(type(value) is float for value in checked[0])

    def test_a_wrong_dimension_is_refused_here_not_at_create_index(self) -> None:
        with pytest.raises(EmbeddingError, match=r"vector 1 has 3 dimensions, expected 4"):
            check_vectors([unit(1, 0, 0, 0), unit(1, 1, 1)], expected=2, dims=DIMS)

    def test_an_unnormalized_vector_is_refused(self) -> None:
        # What MiniLM returns when normalize_embeddings is dropped: right shape,
        # wrong length, and cosine ranking quietly goes wrong.
        with pytest.raises(EmbeddingError, match=r"vector 0 has norm 2\.0000, expected 1\.0"):
            check_vectors([[2.0, 0.0, 0.0, 0.0]], expected=1, dims=DIMS)

    def test_the_norm_tolerance_is_tight(self) -> None:
        just_inside = [1.0 + NORM_TOLERANCE / 2, 0.0, 0.0, 0.0]
        just_outside = [1.0 + NORM_TOLERANCE * 2, 0.0, 0.0, 0.0]
        check_vectors([just_inside], expected=1, dims=DIMS)
        with pytest.raises(EmbeddingError, match="norm"):
            check_vectors([just_outside], expected=1, dims=DIMS)

    def test_a_zero_vector_is_refused(self) -> None:
        with pytest.raises(EmbeddingError, match=r"norm 0\.0000"):
            check_vectors([[0.0] * DIMS], expected=1, dims=DIMS)

    @pytest.mark.parametrize("bad", [math.nan, math.inf])
    def test_a_non_finite_component_is_refused(self, bad: float) -> None:
        with pytest.raises(EmbeddingError, match="NaN or infinite"):
            check_vectors([[bad, 0.0, 0.0, 0.0]], expected=1, dims=DIMS)

    def test_one_vector_per_document_or_the_batch_is_refused(self) -> None:
        # Writing fewer vectors than documents would pair the wrong vector with
        # the wrong listing, or silently leave some NULL.
        with pytest.raises(EmbeddingError, match="returned 1 vectors for 2 documents"):
            check_vectors([unit(1, 0, 0, 0)], expected=2, dims=DIMS)

    def test_every_vector_is_checked_not_just_the_first(self) -> None:
        vectors = [unit(1, 0, 0, 0)] * 9 + [[3.0, 0.0, 0.0, 0.0]]
        with pytest.raises(EmbeddingError, match="vector 9"):
            check_vectors(vectors, expected=10, dims=DIMS)


class TestProgress:
    def test_rate_and_eta(self) -> None:
        progress = Progress(embedded=500, total=2_000, elapsed_s=10.0)
        assert progress.rate == 50.0
        assert progress.eta_s == 30.0

    def test_no_rate_before_any_time_has_passed(self) -> None:
        progress = Progress(embedded=0, total=100, elapsed_s=0.0)
        assert progress.rate == 0.0
        assert progress.eta_s is None
        assert "ETA --" in progress.describe()

    def test_the_line_says_how_far_and_how_fast(self) -> None:
        line = Progress(embedded=46_000, total=92_000, elapsed_s=800.0).describe()
        assert line == "embedded 46,000/92,000 (50.0%) at 57.5/s, ETA 13m20s"

    def test_an_empty_run_is_complete_not_a_division_by_zero(self) -> None:
        assert "(100.0%)" in Progress(embedded=0, total=0, elapsed_s=1.0).describe()

    def test_eta_never_goes_negative(self) -> None:
        # More embedded than counted at the start: a load added listings mid-run.
        assert Progress(embedded=120, total=100, elapsed_s=1.0).eta_s == 0.0


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [(0, "0s"), (59.4, "59s"), (75, "1m15s"), (3600, "1h00m00s"), (3725, "1h02m05s")],
)
def test_format_duration(seconds: float, expected: str) -> None:
    assert format_duration(seconds) == expected


class TestTheModelIsImportedLazily:
    def test_the_cli_imports_without_torch_or_sentence_transformers(self) -> None:
        """CI does not install the `embed` extra; nothing it runs may need it.

        Checked in a fresh interpreter, because this one may already have the
        modules loaded by some other test. It holds whether or not the extra is
        installed locally, which is what makes it worth running with it present.
        """
        probe = (
            "import sys, scout.cli, scout.data.embed; "
            "print(sorted(m for m in ('torch', 'sentence_transformers') if m in sys.modules))"
        )
        # A fixed argv: this interpreter and a literal probe, nothing user-supplied.
        result = subprocess.run(  # noqa: S603
            [sys.executable, "-c", probe], capture_output=True, text=True, check=True
        )
        assert result.stdout.strip() == "[]"

    def test_no_other_module_imports_sentence_transformers(self) -> None:
        from pathlib import Path

        src = Path(embed_module.__file__).parents[1]
        importers = sorted(
            str(path.relative_to(src))
            for path in src.rglob("*.py")
            if "sentence_transformers" in path.read_text(encoding="utf-8")
        )
        assert importers == ["data/embed.py"]

    def test_a_missing_extra_says_how_to_install_it(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # None in sys.modules makes the import raise ImportError, as it does
        # in an environment without the extra.
        monkeypatch.setitem(sys.modules, "sentence_transformers", None)
        with pytest.raises(EmbeddingError, match="uv sync --extra embed"):
            load_encoder("sentence-transformers/all-MiniLM-L6-v2", batch_size=8)


class TestTheEncoderWrapper:
    def test_it_asks_the_library_to_normalize(self) -> None:
        """The flag is the first line of defence; `check_vectors` is the second."""

        class FakeArray:
            def __init__(self, rows: list[list[float]]) -> None:
                self.rows = rows

            def tolist(self) -> list[list[float]]:
                return self.rows

        class FakeModel:
            def __init__(self) -> None:
                self.kwargs: dict[str, object] = {}

            def encode(self, texts: list[str], **kwargs: object) -> FakeArray:
                self.kwargs = kwargs
                return FakeArray([unit(1, 0, 0, 0) for _ in texts])

        model = FakeModel()
        encoder = embed_module.SentenceTransformerEncoder(model, batch_size=16)
        assert encoder.encode(["a", "b"]) == [unit(1, 0, 0, 0)] * 2
        assert model.kwargs["normalize_embeddings"] is True
        assert model.kwargs["batch_size"] == 16

    def test_an_encoder_crash_names_the_listings_it_was_encoding(self) -> None:
        class Crashing:
            def encode(self, texts: object) -> list[list[float]]:
                raise RuntimeError("out of memory")

        with pytest.raises(
            EmbeddingError, match=r"encoding listings 41\.\.44 failed: out of memory"
        ):
            embed_module._encode(Crashing(), [41, 42, 44], ["a", "b", "c"], DIMS)

    def test_a_bad_vector_is_named_by_its_listing_not_its_position(self) -> None:
        """Every re-run stops at the same document, so the operator needs its id."""

        class OneBad:
            def encode(self, texts: object) -> list[list[float]]:
                return [unit(1, 0, 0, 0), [5.0, 0.0, 0.0, 0.0], unit(0, 1, 0, 0)]

        with pytest.raises(EmbeddingError, match=r"listing 42's vector has norm 5\.0000"):
            embed_module._encode(OneBad(), [41, 42, 44], ["a", "b", "c"], DIMS)


def report(*, listings: int, missing: int, missing_document: int = 0) -> EmbedReport:
    return EmbedReport(
        embedded=listings - missing,
        batches=1,
        model_load_s=0.0,
        elapsed_s=1.0,
        listings=listings,
        missing=missing,
        missing_document=missing_document,
    )


class TestWhatCountsAsDone:
    """The CLI exits non-zero unless `complete`; a partial run must never pass."""

    def test_every_listing_embedded_is_complete(self) -> None:
        assert report(listings=92_633, missing=0).complete

    def test_one_listing_without_a_vector_is_not(self) -> None:
        # It would be silently absent from every ranked scan.
        assert not report(listings=92_633, missing=1).complete

    def test_a_listing_with_no_document_is_not(self) -> None:
        assert not report(listings=10, missing=1, missing_document=1).complete

    def test_an_empty_table_is_not(self) -> None:
        # Nothing missing out of nothing: embed ran before load.
        assert not report(listings=0, missing=0).complete
