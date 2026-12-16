# RPG gameplay implementation plan

**Goal** — Connect persistent tabletop state to roleplay in the requested order.
**Architecture** — Extend the existing RPGService, per-owner RPGRepository, FastAPI and MCP tools. Keep native chat in charge of conversation history.
**Tech stack** — Python 3.12, pytest, SQLite, FastAPI, React, Vitest and Playwright.
**Spec** — [RPG gameplay](../../Design/RPG-gameplay.md).
**ADR check** — ADR required: yes. [ADR-336](../../ADR/336-rpg-session-continuation.md) defines the baseline required for deterministic replay. ADR-069 governs API generation.

## Stage 1 — Campaign continuity (TASK-16476)

Status: Complete

- [x] In `tests/RPG/test_rpg_continuity.py`, prove that a new session inherits committed world records while excluding pending proposals, notes and rolls. Verify that an independent branch rebuilds after changes to its parent.
- [x] Add `continue_from={"session_id": 1, "expected_snapshot_version": 2}` to `RPGSessionCreateRequest` and pass the validated pair through `endpoints/rpg.py` and `core/RPG/service.py`. Preserve old retry hashes.
- [x] In `core/DB_Management/RPG_DB.py`, resolve the source after replay detection. Validate ownership, campaign, adapter and version, persist the projected state at version zero, and replay subsequent events over that baseline. Use `GET /sessions/{id}/snapshot?version=0` to check provenance.
- [x] Verify 201, 404, 409, 422 and same-key retry behavior in `tests/RPG/test_rpg_api.py`. Run the RPG tests and Bandit. Regenerate the API contract before committing.

## Stage 2 — Chat integration (TASK-16477)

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

Follow the remaining task dependencies, one tested increment per feature. Start with the workspace, then character sheets, GM turns and encounters. Continue through summaries, custom systems, multiplayer and tabletop. Each has its own acceptance tests in Backlog. Design the shared ownership boundary before implementing multiplayer. Verify the browser flow, model receipts and per-account server permissions. The Chromium workflow runs with a mocked API. Separate FastAPI tests exercise the server with mocked model output and multiple test principals. A single end-to-end deployment with two live accounts remains unverified.

ADR check — ADR required: yes. [ADR-337](../../ADR/337-rpg-roleplay-link.md) defines explicit consent and receipt ownership for linked turns. [ADR-338](../../ADR/338-rpg-explicit-party-projection.md) defines membership and the shared view.

### Workspace (TASK-16465)

- [x] Test account changes, keyboard entry, continued play, archive/restore, chat selection, retry, rolls, citations and review with Vitest.
- [x] Add the /rpg route and shared UI. Pin reads to the account and snapshot. Retain the original operation on an uncertain save. Send only explicit saved-character turns using the linked session.
- [x] Exercise create, note, reload and narrow layout with Playwright and verify the scoped TypeScript checks.

### Sheets through encounters (TASK-16466 to TASK-16468)

- [x] Test a versioned sheet inside actor.upserted across all bundled systems, including resource limits, check modifiers, replay and continuation. Expose validated editing and checks in the workspace.
- [x] Test a guided GM turn with a mock character, a check, rules evidence, invalid output and declined changes. Keep game changes on the pending proposal path.
- [x] Test explicit initiative, rounds, expired conditions and resources in the reducer. Verify the journal and resumed sessions use the same order.

### Campaign extensions (TASK-16469 to TASK-16472)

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
| TASK-16473 | Merge the fetched dev revision into the local RPG branch and check both parents. | In progress |
| TASK-16474 | Keep upstream decisions intact, repair RPG references and check the task IDs and API contract. | In progress |
| TASK-16475 | Exercise a GM and player on a running multi-user server, including reconnection, movement and revocation. | Pending |
