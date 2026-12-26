# Upgrade pgvector collection ownership

**Schedule downtime before switching versions.** New pgvector collections
use `vo_u<account ID>_<collection>`. Both earlier forms, `vs_<collection>`
and `vs_u<account ID>_<collection>`, remain invisible until reconciled.
A historic collection called `u11_notes` produces the same table as account
11's later `notes` collection. The name alone cannot establish ownership.
This procedure leaves Chroma collections alone.

## Prepare a reviewed inventory

1. Stop writers, API processes and workers. Back up the PostgreSQL database
   and per-user vector store registries together. Test the upgrade on a restore.
2. Connect as the table owner with the application's schema first in the
   search path. Confirm the database and schema with
   `SELECT current_database(), current_schema();`. Reserve `vo_` for this
   adapter. Investigate pre-existing tables in that namespace before starting.
3. Match each physical table to one account and one logical collection using
   trusted provisioning records and contemporaneous backups. A dedicated
   single-account installation with a verified history can use that account's
   confirmed numeric ID. Check the content history for evidence of mixed
   ownership. Registry entries, names, current login and default account
   settings alone are insufficient. Omit uncertain, mixed or conflicting
   records. Preserve them offline for later reconciliation.
4. Prepare a CSV with header `source_name,owner_id,collection`. Use the
   exact lowercase physical name, the verified positive numeric account ID,
   and the stored logical collection identifier without its old table prefix.
   A verified `vs_vs_abc` belonging to account 11 maps to `vs_vs_abc,11,vs_abc`.
   A verified `vs_u22_notes` created by the owner-prefixed adapter maps to
   `vs_u22_notes,22,notes`. Retain the reviewed mapping for rollback.

## Apply and verify

Run in one psql session from the repository root. Replace the CSV path.
Use the same application schema throughout.

```sql
\set ON_ERROR_STOP on
BEGIN;
CREATE TEMP TABLE verified_pgvector_owners (
    source_name text, owner_id bigint, collection text
) ON COMMIT DROP;
\copy verified_pgvector_owners FROM '/path/to/reviewed.csv' CSV HEADER
\i Docs/Deployment/Database/pgvector-owner-upgrade.sql
SELECT source_name, owner_id, collection,
       to_regclass(format('%I.%I', current_schema(), 'vo_u' || owner_id || '_' || collection)) AS migrated
FROM verified_pgvector_owners;
```

Check that each row resolves to the expected table and the row counts match
the backup. Use `ROLLBACK;` on any discrepancy, otherwise `COMMIT;`.
The [upgrade script](pgvector-owner-upgrade.sql) renames tables in place,
preserving data and indexes. Duplicate sources, missing tables, invalid
mappings, overlong names and destination conflicts abort the entire batch.
Already migrated rows must be omitted on subsequent runs.

Start only the new application version. Verify listing, detail, query and a
test write as the confirmed account. Check that another account sees only
its own stores and unresolved names stay hidden. Friendly names come from
each user's registry. Reconcile stale name reservations separately after
preserving the historical evidence. To roll back before reopening writes,
stop the new processes and restore both backups together. Preserve and
reconcile any later writes before attempting a restore.
