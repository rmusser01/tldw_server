# RPG browser latency and multiplayer replay

TASK-16486 and TASK-16487, December 15, 2026

## Reproduction

Two Chrome profiles used the GM and player accounts on one local multi-user server. Both showed a request timeout of 10 seconds before sign-in and kept that setting throughout. PostgreSQL 18.7 served separate auth and content databases. The content role had neither superuser nor RLS bypass. The content pool retained its default 20-connection maximum. Heavy startup was disabled as in the [earlier pool run](../TASK-16482/README.md). The Jobs bridge, Notes graph maintenance and TTS history cleanup were enabled.

Temporary instrumentation sampled the API thread, timed a 50 ms event-loop heartbeat, owner acquisition, background jobs and response starts, and counted native psycopg checkouts and returns by connection identity. Chrome request listener timings run from request to response headers or abort. The two profiles had separate logins. Companion HTTP clients used the same accounts for setup, concurrency and state assertions. All injected delays were local to this run. No simulation was used for the model response.

1. With a campaign open, click **Refresh workspace** and time the campaigns GET.
2. Hold one Jobs bridge Collections open for 11.5 seconds. Click refresh while the call is held. Repeat after the fix on the same database. The sleep runs on the calling thread and changes neither the browser deadline nor database settings.
3. Hold an independent PostgreSQL owner probe for 2.5 seconds, across its one-second wait. Check the late result and look for rebuilds.
4. Separately withhold the first successful shared action response for 11.5 seconds **after commit**. Verify **Save unconfirmed**, retry in place, compare the two request identities and check the event sequence. Then post the next public action and click the destination immediately.
5. With both workspaces polling, issue five bursts of eight concurrent reads five seconds apart. Check state from both accounts, publish a reviewed live GM response, reconnect, continue the campaign and revoke access.

## Findings and fixes

The server was busy with synchronous database work during browser timeouts. In a run without injected delays a Jobs notification poll took 10.697 seconds alongside 10.740 seconds of event-loop lag. The controlled hold on the original API thread produced 11.772 seconds of lag. Chrome aborted after 10,003 ms although the server eventually produced a 200. Server status alone missed the client failure.

- **TASK-16488** moves lease acquisition, event reads, delivery and checkpoint work into workers. The administrative Jobs context covers the event read. Cancellation waits for owned work before releasing the poll lock.
- **TASK-16489** moves Collections initialization, notification reads and stream polling off the event loop. Late opens are closed on cancellation and stream shutdown waits for pending reads.
- **TASK-16490** addresses a separate 6.655-second pause traced to the TTS history pass opening the media database. Each pass now opens, uses and releases its handles on the same worker.
- **TASK-16491** addresses a second source of latency under load. With only the notification fixes installed, one API action took 11.115 seconds, and an event write took 19.975 seconds with 13.032 seconds spent acquiring the owner during a cache eviction. The one-second probe deadline could force expensive reinitialization even when a pooled checkout was merely slow. PostgreSQL callers on the same loop now share one independent probe per cached instance. After a second the caller can use the owner with its own checkout. Only a successful probe refreshes the health stamp. A late failure evicts only the instance it checked. SQLite keeps its prior timeout behavior.

No new ADR is required. These changes retain the existing storage choice in [ADR-020](../../../ADR/020-db-management-per-user-paths-and-content-backend.md) and the independent checkout ownership in [ADR-080](../../../ADR/080-chacha-postgres-checkouts-owned-by-entry-points.md).

## Controlled comparisons

| Measurement | Original | Final |
| --- | ---: | ---: |
| Chrome campaign refresh, ordinary sample | 189 ms, 200 | 645 ms, 200 |
| Chrome campaign refresh during the same 11.5 s hold | 10,003 ms, aborted | 159 ms, 200 |
| Thread holding the database open | API thread | Worker |
| Browser deadline | 10 s | 10 s |
| Content pool maximum | 20 | 20 |

These single samples isolate blocking under a controlled hold. Host contention varied throughout the run. The ordinary samples do not establish a general speedup. In the final trace the hold ran from 295.096 to 306.600 seconds after launch. The server started sending the campaigns response at 295.542 seconds. The TTS history pass completed on a worker in 101 ms. The shared read returned HTTP 200 in 1.096 seconds while its independent probe took 2.512 seconds to report success. Owner acquisition took 1.002 seconds, including the normal one-second wait.

## Two-account playthrough

The final server resumed the saved session in round two at event 16. A second session repeated the opening on the final server during polling, including denied spectator, out-of-turn, wrong-actor and owner-only operations. Replayed writes returned the original receipts and a distinct stale move returned 409. A Fate check, Fate point spend, round transition and condition expiry persisted.

- **Unconfirmed save** — The server held only the acknowledgment. Chrome aborted at 10,009 ms. **Retry save** kept the same idempotency key and expected version 16. The response arrived in 76 ms with receipt 17. A separate snapshot and the player feed confirmed one event and one copy. No reload was needed.
- **Immediate movement** — The player sent a new public action and clicked D2 within 63 ms. The requests used consecutive expected versions 17 and 18. Chrome resource timings were 193 ms for the action and 194 ms for movement. Both returned 200. The GM saw Sable at D2.
- **Live GM** — The linked GM used local Ollama with `qwen2.5:0.5b`. Rules lookup returned 200, message creation 201 and completion 200. Ollama recorded the completion in 976 ms. The model proposed no events. The GM posted the reviewed narration about a shimmering light on the horizon.
- **Reconnect** — Rejoining showed D2, both actions and the narration exactly once, with neither the hidden token nor the private note. All 40 concurrent reads returned 200 during play.
- **Continuation and revocation** — After event 21 the new session inherited the map, character sheets and one remaining Fate point. It began without table messages, private notes or inherited membership. Revocation removed the original player map and controls and denied reads, writes and an old move receipt.

### Request and pool measurements

The three Chrome resource windows below are disjoint. They cover the final GM document, the player document before reload and the rejoined player document up to the last measurement before revocation. These timings include response transfer. The intentional abort was recorded as 10,011 ms in the resource timeline and 10,009 ms by the request listener. It was the only abort among the 170 measured requests.

| Chrome RPG requests | Count | p95 | Longest successful request |
| --- | ---: | ---: | ---: |
| GM | 95 | 650 ms | 729 ms |
| Player before reconnect, including the injected abort | 38 | 194 ms | 194 ms |
| Player after reconnect | 37 | 615 ms | 654 ms |

The final server recorded 272 RPG responses across browser and companion clients. There were 258 successes, 13 expected access denials (404), one intentionally stale move (409) and zero 5xx responses. Excluding only the deliberately held acknowledgment, the p95 time to response headers was 437 ms, with a maximum of 1,096 ms during the slow probe. All 20 campaign reads returned 200, with p95 200 ms and maximum 637 ms. The action retry took 73 ms on the server, the new action 88 ms and the move 189 ms. All 11 recorded health probes succeeded. No owner was evicted. Maximum measured event-loop lag from the first session read was 423 ms. The isolated startup logged a missing Evaluations configuration file on both builds, outside gameplay.

The GM session had 74 successful reads spanning 335.8 seconds. The shared view had 75 spanning 319.1 seconds. Peak simultaneous content checkouts were 8 of 20. The native pool recorded 10 queued acquisitions totaling 88 ms of waiting and no checkout or return errors. At 621.6 seconds, 9.6 seconds after the last RPG response, all 8,652 content checkouts had been returned. All eight open connections were available with no waiters. The GM and shared routes returned all 1,271 and 703 checkouts across the instrumented pools. Notes graph maintenance returned all 138.

## Regression checks

The original code failed the new notification thread checks, the TTS thread check and both delayed PostgreSQL probe cases. Separate runs passed 398 RPG, notification, dependency and Notes tests, 263 startup, media and TTS tests, and 99 ChaCha cache, health and HTTP ownership tests. The final focused run passed 25 tests across all four changes, including cancellation. These runs overlap. Ruff check, Ruff format and diff checks passed. Bandit reported no production findings. With test assertions excluded, all five B108 findings were existing string literals in TTS sanitization tests, verified against the original file.
