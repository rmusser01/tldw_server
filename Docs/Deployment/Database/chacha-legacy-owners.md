# Recovering historical ChaChaNotes owners

The server caches one database per authenticated owner. On shared PostgreSQL,
`notes.client_id`, `character_cards.client_id`, `app.current_user_id` and
`app.user_id` use the owner’s canonical user ID. A worker name, voice label or
device ID cannot establish ownership. The server never claims old labels on
startup. Keep the [deployment policies](postgres-rls-policies.sql) in place.

SQLite files remain per owner. Keep historical client IDs and sync logs intact.
A standalone SQLite writer or a sync projection can still stamp a device ID.
The PostgreSQL procedure below does not apply to SQLite.

## Decide which PostgreSQL rows can be recovered

1. Stop writers, workers and sync. Back up the content database and associated
   sync state, and rehearse on a restored copy. Use the current ChaCha schema
   in `public` and an offline maintenance role with full visibility. Keep the
   restricted serving role and forced row policies unchanged.
2. Inventory notes and cards whose `client_id` contains letters. For each
   candidate, record table, exact ID, original label, version and creation time.
   Match each individual row to independent evidence of its original owner,
   such as a trusted creation record containing both the row ID and account
   ID. Check the account against AuthNZ. A suffix like `-42`, a card name or
   another row sharing `voice_assistant` is insufficient. Leave uncertain,
   conflicting, system and numeric identities untouched.
3. Include only standalone records. Check for message or conversation links,
   attachments, tasks, personas, graph edges, sync receipts, outbox entries,
   external deletion reservations and other references, including relationships
   stored outside foreign keys. Exclude any record with outstanding relationships
   or deletion intent.
4. For linked records, keep the original rows isolated. Use an owner-verified
   backup of the complete related dataset or plan a separate transactional
   repair that reconciles all dependent owners and deletion barriers on a
   restored copy first. Preserve sync receipts and history. Never discard a
   receipt or sever a relationship to make this procedure succeed.

## Apply a reviewed manifest

Retain the approved manifest and backup as the source of historical attribution.
Keep them outside the repository with access restricted to operators. Each CSV
row contains the following fields in order, without a header.

| Field | Value |
| --- | --- |
| kind | `notes` or `character_cards` |
| row_id | Exact note ID or decimal character card ID |
| old_label | Exact stored label |
| expected_version | Reviewed row version |
| owner_id | Independently verified positive decimal user ID |
| evidence_ref | Reference to the trusted creation record |

Open [chacha-legacy-owners.sql](chacha-legacy-owners.sql) in a local maintenance
session. With psql, enable `\set ON_ERROR_STOP on`, issue `BEGIN`, run the
temporary table definition up to the load marker and load the approved file.

```sql
\copy pg_temp.chacha_owner_map FROM '/secure/reviewed-owners.csv' WITH (FORMAT csv)
```

Run the remaining `DO` block in the same transaction. The script checks exact
IDs, labels and versions. It rejects duplicate or empty input, missing rows,
linked notes and incoming foreign keys, including first-create receipts and
character exemplars. It refreshes only derived graph parser state and the
pending graph rebuild entries for the mapped notes. These checks cannot verify
the external evidence, discover every application-level link or inspect other
databases.

Compare every resulting ID, owner, version, deletion flag and content with the
approved manifest and backup. On any error or discrepancy issue `ROLLBACK`
and investigate. Otherwise issue `COMMIT`. Before resuming traffic, verify
through the normal restricted application role that each intended owner can
read their active rows, deleted records stay deleted, another owner cannot
read them, and unresolved labels remain invisible. Retain the recovery
record, including the original labels, evidence references and verification.
