# RPG rapid movement and live PostgreSQL play

ADR required: no. The shared view in [ADR-347](../../ADR/347-rpg-explicit-party-projection.md), linked consent in [ADR-346](../../ADR/346-rpg-roleplay-link.md) and connection ownership in [ADR-080](../../ADR/080-chacha-postgres-checkouts-owned-by-entry-points.md) remain in effect.

## 1. Post and move (TASK-16526)

Complete. With the shared read held back, the original board sent 17 when the server expected 18. It also issued a move before an outstanding post finished. The updated board waits for the submitted action and advances the move only to a newer confirmed sequence. Leaving, changing accounts or losing the post cancels the queued move. A competing edit still requires a refreshed decision.

All 109 component tests passed, including pending, accepted, rejected and abandoned actions. The scoped TypeScript check, Prettier and ESLint passed. In Chrome the action and D2 clicks took 86 ms together. The two requests sent 16 and 17 as their expected sequences. Both returned HTTP 200 and PostgreSQL stored exactly one message and one move.

## 2. PostgreSQL (TASK-16527)

Complete. PostgreSQL rejected the SQLite foreign-key pragma during initial schema creation. RPG now uses the backend catalog, identity columns, a text chat link, returned IDs, named count columns and the backend uniqueness exception. Concurrent first requests use a transaction-scoped advisory lock on PostgreSQL.

The restricted PostgreSQL fixture covered an independent player, move and message receipts, chat linking, a pending proposal, revocation and a continued board. All 275 RPG tests passed including the SQLite cases. Ruff passed. Bandit reported no findings in the changed production code. TASK-16482 tracks a pool timeout during longer live polling.

## 3. AI GM playthrough (TASK-16481)

Complete. The Lantern Coast ran on local PostgreSQL 18.7, with separate authentication and content databases. Both users signed in through Chrome and the live API. The content role had neither superuser nor row security bypass privileges. The player could not see GM notes or the Eel Queen at G5. A spectator could neither post nor move. A player could only move the assigned character on the correct turn.

Sable moved B2 → C2 → D2. Notice rolled 2 against 2, one Fate point was spent and the condition expired in round two. A deliberate stale request returned 409. The immediate post and move succeeded once each. Reloading and rejoining preserved D2 and one copy of the message.

After several minutes of polling, the default 20-connection content pool timed out. Some reads returned 500. No database lock wait was observed in the sampled connections. The temporary server restarted with a pool of 40 and recovered event 18 and D2. This allowed play to finish. The cause and long-run behavior remain open in TASK-16482. No production pool defaults changed.

The local Ollama model `qwen2.5:0.5b` sometimes repeated details or returned invalid suggestions. The GM used a dedicated saved character, an explicit JSON example, low temperature and the supported default repetition penalty. The AI GM panel performed a rules lookup, saved an input and received a live completion. Earlier narration was edited for continuity. The final generated narration was explicitly published unchanged and matched the text in the second browser. No model proposal was applied automatically.

PostgreSQL contained the public action at 17, the move at 18, GM narration at 19 and encounter end at 20. Dawn at Gull Rock inherited character sheets, one remaining Fate point and the map at event zero. No messages, private notes or memberships carried over. Revoking the original player cleared the board, messages and input. Subsequent reads, posts, moves and retries received 404. Local screenshots are under `output/playwright/rpg-16481/`.

### GM response handling (TASK-16483)

The live GM supplied a valid narration and empty event list in one Markdown JSON block. The original UI rejected the wrapper. The panel now accepts one complete JSON block or bare JSON. The size limit runs before extraction and the existing schema validates the entire object. Tests reject extra prose, multiple blocks and unauthorized events. All 118 component tests passed, as did Prettier, ESLint and scoped TypeScript checks.
