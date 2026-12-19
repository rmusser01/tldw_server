# Live RPG replay with the existing llama.cpp server

TASK-16492 · December 16, 2026 · `codex/rpg-gameplay` at `a30cb77277b`

## Result

Both live GM turns used the existing model on port 9931. The second turn required **Retry turn** because inference took longer than Chrome's 10-second request deadline. Recovery returned the saved reply without another model call. The model server was already running and was left unchanged.

The server advertised `../../Language_Models/Qwen-38-27B/RVN-Q8_0-multilingual-mtp.gguf` on both `http://0.0.0.0:9931/v1/models` and its loopback address. The isolated GM chat saved that exact model ID with provider `llama.cpp`. The application sent two nonstreaming POSTs to `http://127.0.0.1:9931/v1/chat/completions` with that ID. Both returned 200. A separate short readiness request before gameplay took 14.83 seconds.

| Linked chat operation | Model request | API request | Outcome |
| --- | ---: | ---: | --- |
| First GM turn via the companion API client | 20.965 s | 22.027 s | Fog swallows the bay, rain misting the rope. |
| Second GM turn via Chrome | 28.334 s | 30.624 s | A barnacled brass lantern surfaces. |
| Retry of the second turn after completion | No new call | 0.272 s | HTTP 200 with `Idempotency-Replayed: true` and `saved: true` |

The companion client allowed 120 seconds for the first model completion. Both Chrome profiles retained the default 10-second request setting. Chrome reported `net::ERR_ABORTED` at 10.034 seconds during the second turn. After checking server completion, the GM clicked **Retry turn**. Two user inputs and two replies advanced chat history from version 1 to 5. The model proposed no events. The GM reviewed each narration and posted it explicitly to the shared table.

## Multiplayer checks

Two non-admin accounts used separate Chrome profiles and companion API clients against a local multi-user server with heavy startup disabled. PostgreSQL 18.7 served separate auth and content databases. The content role had neither superuser nor RLS bypass. Temporary timing probes counted native checkouts and returns and captured model ID, destination, status and elapsed time without recording authorization headers.

1. Create a Fate campaign, link the GM chat, start an encounter and assign Sable. Before assignment the shared view was denied. The spectator could read the public view but could not act or move. Wrong-actor, out-of-turn and owner-only requests were denied. The hidden token and private note remained absent.
2. Retry an action and move with their original keys. Both returned their original receipts. A different stale move returned 409. Resolve a check, spend one Fate point, advance to round two and verify condition expiry.
3. From the player browser post another action and click D2 immediately. The two clicks finished within 166 ms. Both writes returned 200, using expected sequences 17 and 18. The GM saw Sable at D2.
4. Run the GM turn above, share the reviewed text and reconnect. Each narration and the player's D2 action appeared once. The party saw only Sable and Wick. Five bursts of eight simultaneous API reads across both accounts all returned 200.
5. At event 21, end the encounter and start a continuation. The board, sheets and one remaining Fate point carried forward. Table messages, private notes and player membership did not. Revoking access to the original session hid the map and controls and blocked new writes, reads and access to a prior move receipt.

### Observations

The GM and shared-session reads spanned 342.3 and 316.9 seconds respectively. During the browser portion the server recorded 204 RPG responses excluding preflight requests, with 198 successes and six expected permission denials. No RPG route returned a 5xx during that interval. The cold initialization failure below occurred during setup.

Of 139 captured Chrome RPG resource entries, 137 showed HTTP 200. One session read and one event read had no HTTP status after 701 ms and 1,514 ms respectively. Their cause was not established. The longest ordinary RPG resource duration was 3,441 ms. The separate chat completion aborted at the standard deadline as described above.

Native PostgreSQL usage peaked at 11 of the default 20 content connections. At an idle sample after play, 10,009 checkouts had all been returned. All 11 open connections were available. No checkout errors, return errors or unhealthy owner evictions were observed.

## Limitations and follow-up

- TASK-16493 tracks the first authorized campaign read during cold startup. It returned HTTP 503 at 30.484 seconds while the runtime was initializing the owner's PostgreSQL schema. The thread dump sampled `_sync_postgres_sequences`. The next read succeeded in 3.475 seconds. This happened before the first GM call. Host load varied substantially and the development server took about ten minutes to compile the first RPG page.
- TASK-16494 tracks long AI GM requests. The successful manual retry demonstrated recovery after completion. Automatic recovery while generation is pending was not tested.

This was a verification run. No new architecture decision is required. The configuration follows [ADR-020](../../../ADR/020-db-management-per-user-paths-and-content-backend.md) and [ADR-080](../../../ADR/080-chacha-postgres-checkouts-owned-by-entry-points.md). The linked chat and party checks cover the behavior described in proposed [ADR-346](../../../ADR/346-rpg-roleplay-link.md) and [ADR-347](../../../ADR/347-rpg-explicit-party-projection.md). See also the [previous default-settings replay](../TASK-16486/README.md).
