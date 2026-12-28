-- The longest stay a listing takes, beside the shortest one it already has.
--
-- Without it a guest staying two weeks could be offered a place that takes seven
-- nights at most. The London snapshot of 2026-06-19 states a longest stay for all but
-- 5 of its 92,638 rows, and 4,998 of them take fewer than 14 nights.
--
-- Nullable, and NULL means that the source does not say. It is the one column a
-- NULL does not exclude a listing on: the condition is written so that only a listing
-- known to take shorter stays is left out. A database migrated and not loaded since
-- holds NULL everywhere, so it answers as it did before.
--
-- Not a key column of the index, so it is tested after the ranked scan. As a key it
-- would take one of the two slots left of 32, and adding one means building every
-- index again and measuring again whatever was measured on it. A search that comes
-- back short checks every listing in any case.
--
-- Adding a nullable column rewrites no row. Filling it does, for a database that
-- already has its listings: docs/ARCHITECTURE.md section 5 says how.

ALTER TABLE listings ADD COLUMN maximum_nights int4;

COMMENT ON COLUMN listings.maximum_nights IS
    'The longest stay the host allows, in nights. NULL where the source does not say, '
    'which never excludes a listing. Not in the vector index.';
