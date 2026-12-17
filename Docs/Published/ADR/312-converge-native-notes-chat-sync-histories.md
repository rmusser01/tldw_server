# ADR-312 — Converge native Notes and Chat sync histories

Accepted December 10, 2026.

Current dev and the December 2 product-sync checkpoint use SQLite versions 87–89 and PostgreSQL versions 93–95 for different structures. The same version can represent dev’s Study and Persona features or the checkpoint’s note-create receipts and native Chat file ownership.

Dev subsequently shipped conversation scope epochs and workspace tool-binding revisions at SQLite 90–91 and PostgreSQL 96–97. Preserve those installed schemas and native values on upgrade.

On SQLite version 92 and PostgreSQL version 98, identify the installed historical schema before mutation, run the missing steps in a transaction, verify user rows and relationships through the resulting schema, and publish its version atomically. Reject mixed or unrecognized histories before writes. Existing PostgreSQL serving roles retain their current permissions. The home’s external Notes deletion ledger continues to govern restore. Reading-only datasets retain their existing selection when the older capture paths are integrated.

The neutral home reservation carries no content domains. Later explicit product selection is scoped to the installation and canonical dataset. Provisioning an external deletion ledger on the reserved home gives the operator a stable identity before the first Notes confirmation. Other datasets registered to the device confer no product authority on this home.

The server owns the per-device selections in the reserved default dataset’s `explicit_product_selection_v1` metadata. Previously enrolled default datasets retain their original behavior. Both forms support ordinary product edits through their established enrollment.

Version-only upgrade and wholesale replacement both lost feature tables in historical cross-open tests. Populated fixtures exercise repeat-open and rollback on both histories. The companion decision is Chatbook ADR-376. [SQLite catalog fixtures](https://github.com/rmusser01/tldw_server/blob/dev/tldw_Server_API/tests/DB_Management/test_chacha_sync_history.py) · [PostgreSQL role and migration fixtures](https://github.com/rmusser01/tldw_server/blob/dev/tldw_Server_API/tests/DB_Management/test_chacha_sync_history_postgres.py) · [Origin capture decisions](034-durable-server-origin-sync-mutation-batches.md)
