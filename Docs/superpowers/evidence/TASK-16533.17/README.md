# RPG review fixes for [PR #5832](https://github.com/rmusser01/tldw_server/pull/5832)

The review covered `cb47ee134dd`. The last code and test changes are in `8891530f79c`. Each finding has a separate task, TASK-16533.6 through TASK-16533.16. TASK-16533.17 tracks verification and publication.

## Stage 1 — Persistence and retries · Complete

- **.6** PostgreSQL rejected SQLite’s two-argument `MAX`. A conditional update preserves the cursor. Rebuilding a continuation retained the saved actor, board position and initial sequence. A retry returned the stored repair.
- **.7** Archival left the event sequence unchanged. New events, proposals and rolls now check both campaign and session status inside the write transaction. Already accepted requests can replay.
- **.8** Movement checked the current turn before consulting the receipt. Membership and actor assignment still precede replay. Visibility, board identity and turn checks run for new moves only.

## Stage 2 — Party reads and UI recovery · Complete

- **.9** A second PostgreSQL connection revoked access and published a message between the reader’s two queries. One joined statement now reads grants and snapshot at the same point in time. The test also checks the next poll is denied. A separate malformed-grant test stores the invalid entry in the fixture database.
- **.10** Reset the affected guest query after a denied move. This cancels older reads and drops the prior content while a fresh read runs. Tests cover 401, 403 and 404 followed by a 503 and successful recovery.
- **.11** Keep an uncertain continuation on its original checkpoint through both refresh controls. The retry uses the same key and body. A definite conflict still lets the user select the newer checkpoint.

## Stage 3 — Concurrent writes and storage · Complete

- **.12** Two user retries produced a stale sequence and two MCP retries collided on a unique receipt. PostgreSQL now locks the session before receipt lookup. Tests observe the other backend waiting on the first and verify one draw, identical results and one event or proposal.
- **.13** A late probe failure could replace the active database handle, hiding a pending write. Operation-local handle reuse preserves the original checkout until teardown while the next request can rebuild.
- **.14** A restricted checkout could read another owner’s row when given an incorrect owner argument. PostgreSQL now enforces and verifies tenant policies on all six RPG tables, including for the table owner. MCP uses the authenticated owner’s numeric tenant key. Tests cover independent owners, incorrect owner arguments, shared projection and policy repair.

## Stage 4 — Shared errors, outbox and publication · Complete

- **.15** Shared reads, actions and movements return the same unavailable detail for unknown, private and revoked sessions. Owner endpoints retain their own error details.
- **.16** The worker test used to miss acquisition events in its PostgreSQL fixture. Bind the separate outbox writer to that database and verify acquisition and completion for each owner during stop and cancellation.

### Verification

These runs overlap. PostgreSQL tests used the project fixtures with PostgreSQL 18 and a restricted role for isolation checks.

| Scope | Result |
| --- | --- |
| RPG service, repository, party, tabletop, continuity, dice and PostgreSQL during stage 1 | 76 passed |
| RPG PostgreSQL, MCP, tabletop and party after policy changes | 44 passed |
| Concurrent user and MCP rolls with observed blocking | 2 passed |
| Authenticated party and roll/check HTTP routes | 2 passed |
| ChaCha HTTP checkout, late probe and request overhead | 10 passed |
| PostgreSQL media ingest scope | 13 passed |
| RPG UI | 152 passed across 9 test files |
| Five changed UI files | TypeScript, shared ESLint and Prettier passed |
| Backend differential checks | Ruff and mypy passed against the PR merge base |
| Bandit | No new findings. Excluding test assertions, three pre-existing test lines triggered B105 or B108. |

Independent AI review found no remaining critical or important issues after the refresh fix. The follow-up tests use observed PostgreSQL lock waits. The [PR checks](https://github.com/rmusser01/tldw_server/pull/5832/checks) track the published revision. This pass covered the affected suites. It did not include a new live playthrough or the entire local repository suite.

## ADR assessment

No new ADR is required. These changes enforce the existing tenant, checkout, continuation and explicit sharing contracts in [ADR-020](../../../ADR/020-db-management-per-user-paths-and-content-backend.md), [ADR-080](../../../ADR/080-chacha-postgres-checkouts-owned-by-entry-points.md), [ADR-345](../../../ADR/345-rpg-session-continuation.md) and [ADR-347](../../../ADR/347-rpg-explicit-party-projection.md).
