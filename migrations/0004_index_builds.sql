-- A record of every index `scout data index` builds.
--
-- The indexes themselves are not created by a migration. Brindle stores an
-- index as one blob and rewrites all of it on every write, so the index goes in
-- after the rows and their embeddings have landed, as a separate step. This
-- table is what that step leaves behind: how long each build took, how large the
-- result is, and the parameters it was built with.
--
-- It lives in the database rather than in a file because a build describes this
-- database. A timing written to disk outlives the index it measured -- tear the
-- database down and rebuild it, and the file still claims a build time for an
-- index that no longer exists -- while a row here goes with the data it
-- describes. The measurement task and the evaluation report read it from here.
--
-- One row per build, never updated. A rebuild appends rather than overwriting,
-- so a report can say which build its numbers were measured on, and a regression
-- in build time stays visible next to the build it regressed from.
--
-- `ef_search` is recorded beside the build parameters although it is a
-- query-time setting: a recall number without the ef_search it was measured at
-- is meaningless, and this row is where a report looks the configuration up.
-- Scout queries both indexes at the same value -- `brindle.ef_search` and
-- `hnsw.ef_search` alike -- so one column serves both rows.

CREATE TABLE index_builds (
    id                   int4        GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    built_at             timestamptz NOT NULL DEFAULT now(),
    index_name           text        NOT NULL,
    -- 'brindle' or 'hnsw': which extension's access method served the build.
    access_method        text        NOT NULL,
    -- The key columns in index order, the vector first. For the pgvector
    -- baseline that is the one expression it indexes, spelled as SQL.
    key_columns          text[]      NOT NULL,
    m                    int4        NOT NULL,
    ef_construction      int4        NOT NULL,
    ef_search            int4        NOT NULL,
    dims                 int4        NOT NULL,
    maintenance_work_mem text        NOT NULL,
    -- 0 for both builds: Brindle's build is single-threaded, and the pgvector
    -- baseline is held to the same so the two build times compare like for
    -- like. Recorded rather than assumed, so a later change is visible.
    parallel_workers     int4        NOT NULL,
    rows_indexed         int4        NOT NULL,
    build_seconds        float8      NOT NULL,
    size_bytes           int8        NOT NULL,
    extension_version    text        NOT NULL,

    CONSTRAINT index_builds_access_method_known CHECK (access_method IN ('brindle', 'hnsw')),
    CONSTRAINT index_builds_key_columns_present CHECK (cardinality(key_columns) >= 1),
    CONSTRAINT index_builds_build_seconds_not_negative CHECK (build_seconds >= 0),
    CONSTRAINT index_builds_size_not_negative CHECK (size_bytes >= 0)
);

COMMENT ON TABLE index_builds IS
    'One row per index built by scout data index: parameters, build time and '
    'on-disk size. Append-only. Carries no listing data.';
