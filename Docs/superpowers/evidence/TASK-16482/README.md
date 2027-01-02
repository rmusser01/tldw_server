# PostgreSQL pool lifetime during RPG play (TASK-16482, TASK-16485 and TASK-16484)

No new ADR required. Keep the shared content backend from [ADR-020](../../../ADR/020-db-management-per-user-paths-and-content-backend.md) and apply the checkout ownership rules from [ADR-080](../../../ADR/080-chacha-postgres-checkouts-owned-by-entry-points.md).

## How to reproduce

The replay ran on December 15, 2026.

Two Chrome profiles and two API clients used the same GM and player accounts on a local multi-user server. Auth and content used separate PostgreSQL 18.7 databases. The content role had neither superuser nor RLS bypass. Heavy startup was disabled, and the Notes graph worker ran at its normal five-second interval. Temporary instrumentation paired native psycopg checkouts and returns by connection identity and recorded call sites and pool statistics every three seconds.

With both workspaces polling, issue five bursts of eight simultaneous reads across the two accounts, five seconds apart. Each burst reads the GM session, party, events and snapshot, both campaign lists and two shared views.

At 249.8 seconds after launch, all 20 slots were held and two requests were queued. Every outstanding checkout came from the Notes graph maintenance pass reading projection status. At this sample the GM routes had returned 510 of 510 checkouts and shared routes 228 of 228 across the instrumented pools. The content pool then reported four checkout errors and seven waiters before shutdown. PostgreSQL can report idle sessions while the application still holds them.

## Checkout ownership and regression

The maintenance loop gives cached owner handles to a rotating set of executor threads. Without an operation, each thread kept a separate connection per owner for later use. Nine threads held two each and two more held one each. The regression runs a pass on a live executor thread against a restricted PostgreSQL backend. Before the fix, both an empty queue and a failed batch took one connection and returned zero.

Each maintenance pass now opens its own ChaCha operation for one owner. It releases its checkout on success and on exceptions while leaving other operations, the cached handle and the shared pool intact. Both regression cases now pass. The HTTP code, pool size, worker cadence and server timeouts are unchanged.

## Replay on the default pool

The server restarted on the same database with the same 20-connection maximum. The GM and player resumed the saved session. All 40 requests in the repeated read bursts returned HTTP 200. Both views polled together for more than ten minutes. The final polling interval included 48 GM and 52 shared session reads.

| Measurement | Before repair | After repair |
| --- | ---: | ---: |
| Default content pool limit | 20 | 20 |
| Peak simultaneous content checkouts | 20 | 13 |
| Checkouts still held by Notes graph maintenance at sample | 20 | 0 |
| Connections available at sample | 0 of 20 | 13 of 13 |
| Queued callers at sample | 2 | 0 |

The [pool measurements](pool-summary.json) compare two samples. The first captured exhaustion. The second was 45.6 seconds after the last RPG request, with background work still enabled. The content pool had returned 11,949 of 11,949 checkouts, including 325 maintenance checkouts. No pool errors occurred. The two RPG route groups returned all 1,097 GM and 784 shared checkouts across the instrumented pools. Of 263 RPG responses, 251 succeeded, 11 denied access as expected and one rejected a stale move. No RPG request returned a server error.

### Gameplay checks

- The player could see two public tokens. The hidden token and private note were absent. Spectator, out-of-turn, wrong-actor and owner-only operations were denied.
- Retrying the same action and move reused their receipts. A distinct stale move returned 409. A Fate check, resource spend, round advance and condition expiry persisted.
- In Chrome the player submitted an action and clicked D2 within 192 ms. Both writes returned 200 with consecutive expected versions 17 and 18. The GM saw Sable at D2.
- Local Ollama served a live Qwen 2.5 0.5B turn. The GM reviewed and posted its narration. After reconnect the player saw each action once and the published narration.
- After event 21 the continuation kept the map, sheets and remaining Fate point. It started without table messages, private notes or inherited player membership. Revocation removed the original table from the player browser and blocked reads, writes and a previous move receipt.

### Separate latency observation

The host was heavily loaded. With the standard 10-second browser wait, Chrome aborted campaign reads and marked one committed action unconfirmed. A read showed exactly one saved copy at event 17 and no following move. The two disposable profiles used a 90-second request deadline for the rest of the browser checks. Six unhealthy-cache warnings appeared during the run even with spare pool capacity. [TASK-16486](../../../../backlog/tasks/task-16486%20-%20RPG---Investigate-slow-campaign-loads-and-unconfirmed-shared-actions-under-host-contention.md) tracks latency and recovery separately.

### Verification

- All 275 RPG tests passed, including the PostgreSQL multiplayer test.
- All 53 worker, Notes graph, legacy checkout and operation scope tests passed. The first run hit the 300-second pytest limit importing the full app. The rerun used a 900-second per-test limit, with no application setting changes.
- Run the regression directly with `python -m pytest tldw_Server_API/tests/Notes_Graph/integration/test_graph_projection_maintenance.py -k postgres_maintenance` using the project PostgreSQL fixture.
- Ruff lint and format checks passed. Bandit found no issues in the worker or test, with the assertion rule excluded for the test.
