"""The pure half of the index build: key columns, the DDL, and the plan checks.

No database. What is asserted is what would otherwise surface minutes into a
build on the real data -- or never: an index declared one column short builds
without complaint and quietly post-filters that column forever.
"""

from __future__ import annotations

import pytest

from scout.data.amenities import (
    FIXED_INDEX_FILTER_COLUMNS,
    MAX_INDEX_KEY_COLUMNS,
    indexed_amenity_columns,
)
from scout.data.index import (
    BRINDLE_INDEX,
    EF_CONSTRUCTION,
    FILTER_COLUMN_ORDER,
    PARALLEL_WORKERS,
    PGVECTOR_INDEX,
    IndexBuildError,
    M,
    brindle_index_ddl,
    brindle_probe_query,
    check_amenity_columns,
    check_brindle_plan,
    check_pgvector_plan,
    format_bytes,
    pgvector_embedding,
    pgvector_index_ddl,
    pgvector_probe_query,
    plan_key_columns,
    plan_nodes,
    render_plan,
)

AMENITIES = indexed_amenity_columns()


def _plan(*scan_keys: tuple[str, str], index: str = BRINDLE_INDEX) -> dict[str, object]:
    """An EXPLAIN (FORMAT JSON) tree: a Limit over one index scan, with an InitPlan.

    The InitPlan is an index scan on the primary key with an `Index Cond` of its
    own, so a check that searched the whole plan for "Index Cond" would pass on
    it even when the Brindle scan had none.
    """
    init_plan = {
        "Node Type": "Index Scan",
        "Parent Relationship": "InitPlan",
        "Index Name": "listings_pkey",
        "Index Cond": "(id = 1)",
    }
    scan: dict[str, object] = {
        "Node Type": "Index Scan",
        "Parent Relationship": "Outer",
        "Index Name": index,
    }
    scan.update(dict(scan_keys))
    return {"Node Type": "Limit", "Plans": [init_plan, scan]}


CONDITION = ("Index Cond", "((price_gbp < '200'::double precision) AND (accommodates >= 2))")
ORDER = ("Order By", "(embedding <=> (InitPlan 1).col1)")
PUSHED_DOWN = _plan(CONDITION, ORDER)


class TestKeyColumns:
    def test_the_filter_order_is_exactly_the_fixed_filter_columns(self) -> None:
        """Reordered, never trimmed: a column left out is a column post-filtered."""
        assert sorted(FILTER_COLUMN_ORDER) == sorted(FIXED_INDEX_FILTER_COLUMNS)
        assert len(set(FILTER_COLUMN_ORDER)) == len(FILTER_COLUMN_ORDER)

    def test_the_vector_comes_first_then_filters_then_amenities(self) -> None:
        columns = plan_key_columns(AMENITIES)
        assert columns[0] == "embedding"
        assert columns[1 : 1 + len(FILTER_COLUMN_ORDER)] == FILTER_COLUMN_ORDER
        assert columns[1 + len(FILTER_COLUMN_ORDER) :] == AMENITIES

    def test_todays_schema_spends_thirty_of_thirty_two(self) -> None:
        assert len(plan_key_columns(AMENITIES)) == 30

    def test_exactly_thirty_two_is_allowed(self) -> None:
        spare = [f"has_spare_{n}" for n in range(MAX_INDEX_KEY_COLUMNS - 30)]
        assert len(plan_key_columns([*AMENITIES, *spare])) == MAX_INDEX_KEY_COLUMNS

    def test_a_thirty_third_column_is_refused_with_the_arithmetic(self) -> None:
        spare = [f"has_spare_{n}" for n in range(MAX_INDEX_KEY_COLUMNS - 30 + 1)]
        with pytest.raises(IndexBuildError) as refused:
            plan_key_columns([*AMENITIES, *spare])
        message = str(refused.value)
        assert "1 vector + 16 filter columns + 16 amenity columns = 33" in message
        assert "PostgreSQL allows 32" in message

    def test_an_amenity_named_like_a_filter_column_is_refused(self) -> None:
        with pytest.raises(IndexBuildError, match="also fixed filter columns"):
            plan_key_columns([*AMENITIES, "price_gbp"])

    def test_a_repeated_amenity_column_is_refused(self) -> None:
        with pytest.raises(IndexBuildError, match="repeat"):
            plan_key_columns([*AMENITIES, AMENITIES[0]])


class TestAmenityColumns:
    LISTINGS = (*AMENITIES, "instant_bookable", "host_is_superhost")

    def test_agreement_passes_with_nothing_unnamed(self) -> None:
        assert check_amenity_columns(sorted(AMENITIES), self.LISTINGS, AMENITIES) == ()

    def test_a_column_no_spelling_maps_to_is_reported_not_refused(self) -> None:
        """A city where nobody lists a crib still has the column; it is just false."""
        lookup = [c for c in AMENITIES if c != "has_crib"]
        assert check_amenity_columns(lookup, self.LISTINGS, AMENITIES) == ("has_crib",)

    def test_a_column_missing_from_listings_is_refused(self) -> None:
        """Building without it would make every filter on it a silent `Filter`."""
        listings = [c for c in self.LISTINGS if c != "has_gym"]
        with pytest.raises(IndexBuildError, match=r"no boolean column for \['has_gym'\]"):
            check_amenity_columns(AMENITIES, listings, AMENITIES)

    def test_a_column_the_code_does_not_know_is_refused(self) -> None:
        with pytest.raises(IndexBuildError, match=r"\['has_hot_tub'\], which the code does not"):
            check_amenity_columns([*AMENITIES, "has_hot_tub"], self.LISTINGS, AMENITIES)

    def test_the_refusals_name_the_fix(self) -> None:
        with pytest.raises(IndexBuildError, match=r"scout data migrate"):
            check_amenity_columns(AMENITIES, (), AMENITIES)
        with pytest.raises(IndexBuildError, match=r"scout data amenities --backfill"):
            check_amenity_columns([*AMENITIES, "has_x"], self.LISTINGS, AMENITIES)


class TestDdl:
    def test_brindle_ddl_declares_every_filter_as_a_key_column(self) -> None:
        ddl = brindle_index_ddl("public", plan_key_columns(AMENITIES)).as_string()
        prefix = f'CREATE INDEX "{BRINDLE_INDEX}" ON "public"."listings" USING brindle'
        assert ddl.startswith(prefix)
        assert '"embedding" brindle_vector_cosine_ops' in ddl
        assert f"WITH (m = {M}, ef_construction = {EF_CONSTRUCTION})" in ddl
        # INCLUDE columns are not pushed down; none may appear.
        assert "INCLUDE" not in ddl
        for column in (*FILTER_COLUMN_ORDER, *AMENITIES):
            assert f'"{column}"' in ddl

    def test_names_are_quoted_as_identifiers_not_concatenated(self) -> None:
        """A name read from a table is data; it never becomes SQL."""
        hostile = 'has_x" bool); DROP TABLE listings; --'
        ddl = brindle_index_ddl("public", ("embedding", hostile)).as_string()
        assert '"has_x"" bool); DROP TABLE listings; --"' in ddl

    def test_the_vector_must_be_key_column_one(self) -> None:
        with pytest.raises(IndexBuildError, match="key column 1"):
            brindle_index_ddl("public", ("price_gbp", "embedding"))

    def test_a_rebuild_can_name_the_index_it_builds(self) -> None:
        """The replacement is built under a temporary name and renamed into place."""
        columns = plan_key_columns(AMENITIES)
        assert '"tmp_b" ON' in brindle_index_ddl("public", columns, index_name="tmp_b").as_string()
        assert '"tmp_h" ON' in pgvector_index_ddl("public", 8, index_name="tmp_h").as_string()

    def test_both_indexes_share_the_build_parameters(self) -> None:
        brindle = brindle_index_ddl("public", plan_key_columns(AMENITIES)).as_string()
        baseline = pgvector_index_ddl("public", 384).as_string()
        parameters = f"WITH (m = {M}, ef_construction = {EF_CONSTRUCTION})"
        assert parameters in brindle and parameters in baseline
        assert (M, EF_CONSTRUCTION) == (16, 64)

    def test_the_baseline_is_single_threaded_like_brindle(self) -> None:
        """The constant asked for; the integration test checks what the server ran."""
        assert PARALLEL_WORKERS == 0

    def test_the_baseline_indexes_the_brindle_vector_cast_to_pgvector(self) -> None:
        baseline = pgvector_index_ddl("public", 384).as_string()
        assert baseline == (
            f'CREATE INDEX "{PGVECTOR_INDEX}" ON "public"."listings" USING hnsw '
            '((("embedding"::real[])::vector(384)) vector_cosine_ops) '
            f"WITH (m = {M}, ef_construction = {EF_CONSTRUCTION})"
        )

    def test_the_baseline_query_spells_the_indexed_expression(self) -> None:
        """Any other spelling plans an exact scan, and the baseline looks perfect."""
        expression = pgvector_embedding(384).as_string()
        query = pgvector_probe_query("public", 384).as_string()
        assert f"ORDER BY {expression} <=>" in query
        assert expression in pgvector_index_ddl("public", 384).as_string()

    def test_the_probe_query_filters_and_ranks(self) -> None:
        query = brindle_probe_query("public").as_string()
        assert "WHERE price_gbp < 200 AND accommodates >= 2" in query
        assert 'ORDER BY "embedding" <=>' in query


class TestPlanChecks:
    def test_a_pushed_down_plan_passes(self) -> None:
        check_brindle_plan(PUSHED_DOWN, "plan")

    def test_the_tree_is_walked_depth_first(self) -> None:
        names = [node.get("Index Name") for node in plan_nodes(PUSHED_DOWN)]
        assert names == [None, "listings_pkey", BRINDLE_INDEX]

    def test_a_sequential_scan_is_refused(self) -> None:
        plan = {
            "Node Type": "Limit",
            "Plans": [{"Node Type": "Seq Scan", "Filter": CONDITION[1]}],
        }
        with pytest.raises(IndexBuildError, match="did not use"):
            check_brindle_plan(plan, "plan")

    def test_an_index_cond_on_another_node_does_not_count(self) -> None:
        """The InitPlan's primary-key lookup is not pushdown."""
        with pytest.raises(IndexBuildError, match="price_gbp, accommodates was not pushed"):
            check_brindle_plan(_plan(ORDER), "plan")

    def test_a_post_filter_on_the_brindle_index_is_refused(self) -> None:
        """The index was used, but the predicate was applied after it."""
        plan = _plan(ORDER, ("Filter", CONDITION[1]))
        with pytest.raises(IndexBuildError, match="not pushed"):
            check_brindle_plan(plan, "plan")

    def test_a_partial_pushdown_is_refused(self) -> None:
        plan = _plan(
            ("Index Cond", "(price_gbp < '200'::double precision)"),
            ORDER,
            ("Filter", "(accommodates >= 2)"),
        )
        with pytest.raises(IndexBuildError, match="accommodates was not pushed"):
            check_brindle_plan(plan, "plan")

    def test_a_filter_beside_a_full_pushdown_is_refused(self) -> None:
        plan = _plan(CONDITION, ORDER, ("Filter", "(has_gym)"))
        with pytest.raises(IndexBuildError, match="applied after the scan"):
            check_brindle_plan(plan, "plan")

    def test_an_ordering_not_served_by_the_index_is_refused(self) -> None:
        with pytest.raises(IndexBuildError, match="ordering"):
            check_brindle_plan(_plan(CONDITION), "plan")

    def test_the_error_quotes_the_readable_plan(self) -> None:
        with pytest.raises(IndexBuildError, match="the text a person reads"):
            check_brindle_plan(_plan(CONDITION), "the text a person reads")

    def test_a_baseline_that_scans_exactly_is_refused(self) -> None:
        plan = {"Node Type": "Limit", "Plans": [{"Node Type": "Seq Scan"}]}
        with pytest.raises(IndexBuildError, match="exact search under another name"):
            check_pgvector_plan(plan, "plan")

    def test_the_printed_plan_is_rendered_from_the_checked_one(self) -> None:
        assert render_plan(PUSHED_DOWN).splitlines() == [
            "Limit",
            "  ->  InitPlan: Index Scan using listings_pkey",
            "        Index Cond: (id = 1)",
            f"  ->  Index Scan using {BRINDLE_INDEX}",
            f"        Index Cond: {CONDITION[1]}",
            f"        Order By: {ORDER[1]}",
        ]

    def test_a_baseline_sorted_after_its_index_is_refused(self) -> None:
        with pytest.raises(IndexBuildError, match="not for its distance ordering"):
            check_pgvector_plan(_plan(index=PGVECTOR_INDEX), "plan")

    def test_a_baseline_on_its_index_passes(self) -> None:
        check_pgvector_plan(_plan(ORDER, index=PGVECTOR_INDEX), "plan")


@pytest.mark.parametrize(
    ("size", "expected"),
    [
        (0, "0 B"),
        (1023, "1023 B"),
        (2048, "2.0 KiB"),
        (180_224_000, "171.9 MiB"),
        (3 << 30, "3.0 GiB"),
    ],
)
def test_format_bytes(size: int, expected: str) -> None:
    assert format_bytes(size) == expected
