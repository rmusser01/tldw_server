# RPG gameplay implementation plan

**Goal** — Connect persistent tabletop state to roleplay in the requested order.
**Architecture** — Extend the existing RPGService, per-owner RPGRepository, FastAPI and MCP tools. Keep native chat in charge of conversation history.
**Tech stack** — Python 3.12, pytest, SQLite, FastAPI, React, Vitest and Playwright.
**Spec** — [RPG gameplay](../../Design/RPG-gameplay.md).
**ADR check** — ADR required: yes. [ADR-345](../../ADR/345-rpg-session-continuation.md) defines the baseline required for deterministic replay. ADR-069 governs API generation.

## Stage 1 — Campaign continuity (TASK-16517)

Status: Complete

- [x] In `tests/RPG/test_rpg_continuity.py`, prove that a new session inherits committed world records while excluding pending proposals, notes and rolls. Verify that an independent branch rebuilds after changes to its parent.
- [x] Add `continue_from={"session_id": 1, "expected_snapshot_version": 2}` to `RPGSessionCreateRequest` and pass the validated pair through `endpoints/rpg.py` and `core/RPG/service.py`. Preserve old retry hashes.
- [x] In `core/DB_Management/RPG_DB.py`, resolve the source after replay detection. Validate ownership, campaign, adapter and version, persist the projected state at version zero, and replay subsequent events over that baseline. Use `GET /sessions/{id}/snapshot?version=0` to check provenance.
- [x] Verify 201, 404, 409, 422 and same-key retry behavior in `tests/RPG/test_rpg_api.py`. Run the RPG tests and Bandit. Regenerate the API contract before committing.

## Stage 2 — Chat integration (TASK-16524)

Status: Complete

- [x] Test an owned, global, saved character conversation and a missing or mismatched chat. Require explicit links and version checks on writes. Test unlink and replay.
- [x] Introduce the binding in RPGRepository, the service and RPG routes. Exercise a real character turn with a mocked provider. Ensure an ordinary chat never receives RPG data and model changes require review.

## Stage 3 — Context (TASK-16463)

Status: Complete

- [x] Extend `test_rpg_rules_context.py` with a quest and item matching a query plus oversized actors. Prove deterministic ordering, bounded output and omission diagnostics.
- [x] Update `SessionContextBuilder.build` and pass relevance hints from the service. Exercise the same builder for the linked chat, REST and MCP.

## Stage 4 — Rolls and checks (TASK-16464)

Status: Complete

- [x] Exercise seeded d20 and Fate rolls, conflicting keys, stale sequences and approval-required MCP actions. Verify an identical retry returns the same result.
- [x] Reuse `DiceRoller` and `resolve_check` in RPGService. Expose the service through the RPG REST router and MCP module and regenerate the shared API contract.

## Stage 5 — Player experience

Status: Complete

Follow the remaining task dependencies, one tested increment per feature. Start with the workspace, then character sheets, GM turns and encounters. Continue through summaries, custom systems, multiplayer and tabletop. Each has its own acceptance tests in Backlog. Design the shared ownership boundary before implementing multiplayer. Verify the browser flow, model receipts and per-account server permissions. The Chromium workflow runs with a mocked API. Separate FastAPI tests exercise the server with mocked model output and multiple test principals. TASK-16523 below covers a separate run against a live deployment with two accounts.

ADR check — ADR required: yes. [ADR-346](../../ADR/346-rpg-roleplay-link.md) defines explicit consent and receipt ownership for linked turns. [ADR-347](../../ADR/347-rpg-explicit-party-projection.md) defines membership and the shared view.

### Workspace (TASK-16465)

- [x] Test account changes, keyboard entry, continued play, archive/restore, chat selection, retry, rolls, citations and review with Vitest.
- [x] Add the /rpg route and shared UI. Pin reads to the account and snapshot. Retain the original operation on an uncertain save. Send only explicit saved-character turns using the linked session.
- [x] Exercise create, note, reload and narrow layout with Playwright and verify the scoped TypeScript checks.

### Sheets through encounters (TASK-16466 to TASK-16468)

- [x] Test a versioned sheet inside actor.upserted across all bundled systems, including resource limits, check modifiers, replay and continuation. Expose validated editing and checks in the workspace.
- [x] Test a guided GM turn with a mock character, a check, rules evidence, invalid output and declined changes. Keep game changes on the pending proposal path.
- [x] Test explicit initiative, rounds, expired conditions and resources in the reducer. Verify the journal and resumed sessions use the same order.

### Campaign extensions (TASK-16469, TASK-16525, TASK-16515 and TASK-16522)

- [x] Test a recap generated from committed event ranges, then edit, accept and carry it to the next session. Check stale versions and context limits.
- [x] Pin validated declarative rules definitions. Verify a second version leaves existing sessions and their replay unchanged.
- [x] Specify membership and field visibility before sharing state. Test distinct users and revocation on every read and write path.
- [x] Build token movement on the same shared authorization and event contract. Verify keyboard input, stale moves, reconnect and GM privacy.

### Workspace verification

Chromium exercised keyboard entry at a 390-pixel viewport, saved a note and a character token, and verified their positions after reload. The component suites cover each workspace tool. Server tests cover separate player stores, conflicting actions through independent database connections, hidden tokens, replay and revocation. The linked chat tests use a mock model.

## Integration with dev and live play

ADR required: no. The integration preserves the proposed RPG decisions and the accepted decisions on dev. ADR-059 and ADR-084 govern task editing and uniqueness. ADR-069 governs the API contract.

| Stage | Goal and verification | Status |
| --- | --- | --- |
| TASK-16473 | Merge the fetched dev revision into the local RPG branch and check both parents. | Complete |
| TASK-16516 | Keep upstream decisions intact, repair RPG references and check the task IDs and API contract. | Complete |
| TASK-16523 | Exercise a GM and player on a running multi-user server, including reconnection, movement and revocation. | Complete |

### Integration results

The RPG branch started at `b156449d2f4`. Merge `7d072c877fe` incorporated dev at `3f645aeb7f3`. Merge `a1fb6c4355e` brought in the setup and installer changes through `7950d0180fe` that arrived during verification. Both histories are intact.

The ADR index was the only textual conflict. The two accepted decisions on dev are unchanged. The RPG proposals now use ADR-345 through ADR-347, leaving 335 available to its open PR. Continuity, chat and custom rules are tracked under TASK-16517, TASK-16524 and TASK-16525. The task ID check, canonical format check, all 15 task dependencies and the ADR links passed. Regenerating OpenAPI produced no API artifact changes. All 14 selected party, tabletop, API and chat tests passed. Bandit reported no findings in the RPG domain, repository, router or schemas.

### Two-account playthrough on 2026-12-15

Two non-admin accounts signed in independently to a local Next.js and FastAPI deployment backed by disposable SQLite databases. The GM was scripted. The run used the live API for setup and detailed state checks and two Chrome profiles for shared play. It did not exercise PostgreSQL or an external language model.

1. In **The Lantern Coast**, the GM started **Fog at Gull Rock**. Before invitation the second account could not read the session. As a spectator it saw Sable and Wick and could neither post nor move. The GM alone saw the Eel Queen at G5 and the private note.
2. The GM assigned Sable to the player. The server refused an out-of-turn move and control of another character. Sable advanced from B2 to C2. The GM resolved a Notice check at 4 against 2, spent a fate point and advanced to round two. A condition expired.
3. The player posted and immediately tried to move to D2. The board still had the previous event sequence. The UI showed a 409 conflict and refreshed. Retrying once succeeded. The GM saw the message and move automatically. Reloading and rejoining preserved D2. The player saw the closing GM message and encounter end. The session finished with 21 events and six public messages.
4. **Dawn at Gull Rock** inherited the map, character sheets and remaining resources at event zero. It had fresh membership and no previous messages or private notes. The original player could not join without a new invitation.
5. The GM revoked access in the original session. The player view cleared automatically. Reads, posts, movement and replay of a previously accepted move returned 404. The GM still saw 21 events.

### Draft PR integration on 2026-12-16

[TASK-16513 and TASK-16514](https://github.com/rmusser01/tldw_server/pull/5832) cover the draft against dev. Preserve the newer dev search fixture at `681cfa9523d`, regenerate the combined OpenAPI fingerprint and verify the path union with `make openapi-drift-check`. Check the PostgreSQL search, RPG and saved-roleplay suites together. The integration keeps the existing ADR decisions. Multiplayer, prior conflict resolution and continuity now use TASK-16515, TASK-16516 and TASK-16517 to keep the separate dev records intact.
