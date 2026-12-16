-- Run offline in the application schema with a reviewed, session-local mapping.
-- See pgvector-owner-upgrade.md. One statement makes all renames atomic.
DO $upgrade$
DECLARE
    item record;
    destination text;
    target_schema text := current_schema();
BEGIN
    IF EXISTS (SELECT source_name FROM pg_temp.verified_pgvector_owners
               GROUP BY source_name HAVING count(*) > 1) THEN
        RAISE EXCEPTION 'Multiple ownership records for one pgvector table';
    END IF;

    FOR item IN SELECT * FROM pg_temp.verified_pgvector_owners LOOP
        destination := 'vo_u' || item.owner_id || '_' || item.collection;
        IF item.owner_id IS NULL OR item.owner_id < 1
           OR item.collection IS NULL OR item.collection !~ '^[a-z0-9_]+$'
           OR item.source_name IS NULL OR item.source_name NOT IN (
               'vs_' || item.collection, 'vs_u' || item.owner_id || '_' || item.collection
           )
           OR octet_length(destination) > current_setting('max_identifier_length')::integer THEN
            RAISE EXCEPTION 'Invalid pgvector ownership mapping for %', item.source_name;
        END IF;

        IF NOT EXISTS (
            SELECT 1 FROM pg_catalog.pg_class c
            JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace
            JOIN pg_catalog.pg_attribute a ON a.attrelid = c.oid
            WHERE n.nspname = target_schema AND c.relname = item.source_name
              AND c.relkind = 'r' AND a.attname = 'embedding' AND a.atttypid = 'vector'::regtype
        ) THEN
            RAISE EXCEPTION 'Missing pgvector table or vector column for %', item.source_name;
        END IF;

        -- PostgreSQL rejects an existing destination, including a second mapping to it.
        EXECUTE format('ALTER TABLE %I.%I RENAME TO %I', target_schema, item.source_name, destination);
    END LOOP;
END
$upgrade$;
