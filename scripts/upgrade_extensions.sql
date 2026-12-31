-- Moves a database that was loaded under Brindle 0.0.1 and pgvector 0.8.0 to the versions
-- this repository's image carries now. docs/DEVELOPMENT.md § 4 says when and how to run it.
--
-- Brindle has no update from 0.0.1, so its type has to go and come back: the embeddings
-- wait in plain arrays while the extension is dropped and created. Nothing is embedded again.
-- Both vector indexes are dropped, because Brindle's old one cannot be read any more. Build
-- them with `scout data index` afterwards.
--
-- One transaction. It commits only if every embedding and every document is what it was, and
-- anything that goes wrong before then leaves the database as it found it.

\set ON_ERROR_STOP on
SET client_min_messages = warning;
BEGIN;
SET LOCAL lock_timeout = '10s';
SET LOCAL statement_timeout = 0;
LOCK TABLE public.listings IN ACCESS EXCLUSIVE MODE;

DO $$
DECLARE
    here text; server text;
BEGIN
    SELECT installed_version, default_version INTO here, server
    FROM pg_available_extensions WHERE name = 'brindle';
    IF here IS DISTINCT FROM '0.0.1' THEN
        RAISE EXCEPTION 'this moves a database from Brindle 0.0.1, and this one has %',
            coalesce(here, 'none');
    ELSIF server = here THEN
        RAISE EXCEPTION 'this server still carries Brindle 0.0.1: start the new image first';
    END IF;
END
$$;

-- What must not change: how many listings, how many embedded, and a sum over every
-- embedding and every document.
CREATE TEMP TABLE before ON COMMIT DROP AS
SELECT count(*), count(embedding) AS embedded,
       sum(hashtextextended(embedding::real[]::text, 0)) AS embeddings,
       sum(hashtextextended(doc_text, 0)) AS documents
FROM public.listings;

DROP INDEX IF EXISTS public.listings_embedding_brindle, public.listings_embedding_hnsw,
    public.listings_embedding_brindle_building, public.listings_embedding_hnsw_building;

ALTER TABLE public.listings ALTER COLUMN embedding TYPE real[] USING embedding::real[];
-- Without CASCADE, so it refuses if anything else in this database still uses the type.
DROP EXTENSION brindle;
CREATE EXTENSION brindle SCHEMA public;
ALTER TABLE public.listings
    ALTER COLUMN embedding TYPE brindle_vector USING embedding::brindle_vector;
ALTER EXTENSION vector UPDATE;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT FROM before AS b, (
            SELECT count(*), count(embedding) AS embedded,
                   sum(hashtextextended(embedding::real[]::text, 0)) AS embeddings,
                   sum(hashtextextended(doc_text, 0)) AS documents
            FROM public.listings
        ) AS now
        WHERE b IS NOT DISTINCT FROM now
    ) THEN
        RAISE EXCEPTION 'an embedding or a document changed, so nothing was kept';
    END IF;
END
$$;
COMMIT;

SELECT format('%s listings, %s of them embedded, unchanged. Brindle %s, pgvector %s. '
              'Now run: uv run scout data index', count(*), count(embedding),
              (SELECT extversion FROM pg_extension WHERE extname = 'brindle'),
              (SELECT extversion FROM pg_extension WHERE extname = 'vector'))
FROM public.listings;
