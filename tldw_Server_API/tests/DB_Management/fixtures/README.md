# Native sync schema fixtures

These archives contain synthetic databases created by the historical server constructors. The December 2 checkpoint is `91d086fceb`. The development releases are `9c039f852a` and `5dc32728de`.

| Archive | Contents |
| --- | --- |
| `chacha_sqlite_87_89.tar.xz` | Six closed SQLite files at versions 87–89. Their seed data includes a searchable Note, a Chat message, a Document Workspace link and a Persona pack review linked by a cascading foreign key. Checkpoint files also contain the Notes, purge and ordered-file witnesses available at their version. Dev version 89 contains a Persona conversion publication. |
| `chacha_postgres_93_95.tar.xz` | Six plain PostgreSQL 18 dumps at versions 93–95. Each historical constructor used an isolated database and a schema owner with `NOSUPERUSER NOBYPASSRLS`. The dumps retain native constraints, FTS, seed rows, triggers and forced row policies. |
| `chacha_dev_scope_revisions.tar.xz` | Populated SQLite 90/91 files and PostgreSQL 18 96/97 dumps from `5dc32728de`. The historical writer advances a chat scope epoch twice. The later release also stores an existing Workspace binding revision, which must survive upgrade and reopen with the same value. |
| `chacha_pins_sync_histories.tar.xz` | SQLite 92 and PostgreSQL 98 from the released pins constructor `6aa66903be` on the prior dev fixture and the joined Notes/Chat constructor `48c725be98` on the checkpoint fixture. The pins release stored a non-null timestamp on the existing Note and conversation. The joined release retained the populated create receipt and Chat file. |

To regenerate a catalog, run its historical `CharactersRAGDB` constructor with the target version selected on a subclass. Seed the rows through the historical connection. The checkpoint's older targets need a direct Notes insert because the final checkpoint writer already checks its later purge table. Close the SQLite connection to checkpoint its WAL. For PostgreSQL use `pg_dump --inserts --no-owner --no-privileges --no-comments` and omit psql's session-specific restrict lines so psycopg can restore the archive into a fresh fixture-owned database. The current tests add a synthetic Study receipt to each restored dev database before opening the product.

SQLite preflight uses a read-only transaction when the live WAL and shared-memory index exist. SQLite may update a reader mark in the existing `-shm` file. A rejected open preserves the database and durable `-wal` bytes. A closed rejected database retains its original set of files. If a committed WAL outlives its index, or a rollback journal requires recovery, preflight validates a stable private copy before allowing the ordinary database open.

The historical version comes from the constructor that creates each snapshot. Tests restore these archives before running the joined constructor. [Migration decision](../../../../Docs/ADR/152-converge-native-notes-chat-sync-histories.md)
