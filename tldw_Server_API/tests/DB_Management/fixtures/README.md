# Native sync schema fixtures

These archives contain synthetic databases created by the historical server constructors. The December 2 checkpoint is `91d086fceb`. The development release is `9c039f852a`. Each archive contains all three overlapping versions from both histories.

| Archive | Contents |
| --- | --- |
| `chacha_sqlite_87_89.tar.xz` | Six closed SQLite files at versions 87–89. Their seed data includes a searchable Note, a Chat message, a Document Workspace link and a Persona pack review linked by a cascading foreign key. Checkpoint files also contain the Notes, purge and ordered-file witnesses available at their version. Dev version 89 contains a Persona conversion publication. |
| `chacha_postgres_93_95.tar.xz` | Six plain PostgreSQL 18 dumps at versions 93–95. Each historical constructor used an isolated database and a schema owner with `NOSUPERUSER NOBYPASSRLS`. The dumps retain native constraints, FTS, seed rows, triggers and forced row policies. |

To regenerate a catalog, run its historical `CharactersRAGDB` constructor with the target version selected on a subclass. Seed the rows through the historical connection. The checkpoint's older targets need a direct Notes insert because the final checkpoint writer already checks its later purge table. Close the SQLite connection to checkpoint its WAL. For PostgreSQL use `pg_dump --inserts --no-owner --no-privileges --no-comments` and omit psql's session-specific restrict lines so psycopg can restore the archive into a fresh fixture-owned database. The current tests add a synthetic Study receipt to each restored dev database before opening the product.

The historical version comes from the constructor that creates each snapshot. Tests restore these archives before running the joined constructor. [Migration decision](../../../../Docs/ADR/152-converge-native-notes-chat-sync-histories.md)
