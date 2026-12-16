# RPG rapid movement and live PostgreSQL play

ADR required: no. The shared view in [ADR-338](../../ADR/338-rpg-explicit-party-projection.md), linked consent in [ADR-337](../../ADR/337-rpg-roleplay-link.md) and connection ownership in [ADR-080](../../ADR/080-chacha-postgres-checkouts-owned-by-entry-points.md) remain in effect.

## 1. Post and move (TASK-16479)

Complete. With the shared read held back, the original board sent 17 when the server expected 18. It also issued a move before an outstanding post finished. The updated board waits for the submitted action and advances the move only to a newer confirmed sequence. Leaving, changing accounts or losing the post cancels the queued move. A competing edit still requires a refreshed decision.

All 109 component tests passed, including pending, accepted, rejected and abandoned actions. The scoped TypeScript check, Prettier and ESLint passed. In Chrome the action and D2 clicks took 86 ms together. The two requests sent 16 and 17 as their expected sequences. Both returned HTTP 200 and PostgreSQL stored exactly one message and one move.

## 2. PostgreSQL (TASK-16480)

Complete. PostgreSQL rejected the SQLite foreign-key pragma during initial schema creation. RPG now uses the backend catalog, identity columns, a text chat link, returned IDs, named count columns and the backend uniqueness exception. Concurrent first requests use a transaction-scoped advisory lock on PostgreSQL.

The restricted PostgreSQL fixture covered an independent player, move and message receipts, chat linking, a pending proposal, revocation and a continued board. All 275 RPG tests passed including the SQLite cases. Ruff passed. Bandit reported no findings in the changed production code. TASK-16482 tracks a pool timeout during longer live polling.

## 3. AI GM playthrough (TASK-16481)

In progress. Sign two users into the local web application. Use an installed model through linked chat and publish public narration explicitly. Verify rapid movement, privacy, turn order, reconnect and revocation. Record the database and model actually used.
