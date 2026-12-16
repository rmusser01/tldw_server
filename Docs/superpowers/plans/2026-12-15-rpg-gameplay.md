# RPG gameplay implementation plan

**Goal** — Connect persistent tabletop state to roleplay in the requested order.
**Architecture** — Extend the existing RPGService, per-owner RPGRepository, FastAPI and MCP tools. Keep native chat in charge of conversation history.
**Tech stack** — Python 3.12, pytest, SQLite, FastAPI, React, Vitest and Playwright.
**Spec** — [RPG gameplay](../../Design/RPG-gameplay.md).
**ADR check** — ADR required: yes. [ADR-333](../../ADR/333-rpg-session-continuation.md) defines the baseline required for deterministic replay. ADR-069 governs API generation.

## Stage 1 — Campaign continuity (TASK-16461)

Status: Complete

- [x] In `tests/RPG/test_rpg_continuity.py`, prove that a new session inherits committed world records while excluding pending proposals, notes and rolls. Verify that an independent branch rebuilds after changes to its parent.
- [x] Add `continue_from={"session_id": 1, "expected_snapshot_version": 2}` to `RPGSessionCreateRequest` and pass the validated pair through `endpoints/rpg.py` and `core/RPG/service.py`. Preserve old retry hashes.
- [x] In `core/DB_Management/RPG_DB.py`, resolve the source after replay detection. Validate ownership, campaign, adapter and version, persist the projected state at version zero, and replay subsequent events over that baseline. Use `GET /sessions/{id}/snapshot?version=0` to check provenance.
- [x] Verify 201, 404, 409, 422 and same-key retry behavior in `tests/RPG/test_rpg_api.py`. Run the RPG tests and Bandit. Regenerate the API contract before committing.

## Stage 2 — Chat integration (TASK-16462)

Status: Complete

- [x] Test an owned, global, saved character conversation and a missing or mismatched chat. Require explicit links and version checks on writes. Test unlink and replay.
- [x] Introduce the binding in RPGRepository, the service and RPG routes. Exercise a real character turn with a mocked provider. Ensure an ordinary chat never receives RPG data and model changes require review.

## Stage 3 — Context (TASK-16463)

Status: In Progress

- [ ] Extend `test_rpg_rules_context.py` with a quest and item matching a query plus oversized actors. Prove deterministic ordering, bounded output and omission diagnostics.
- [ ] Update `SessionContextBuilder.build` and pass relevance hints from the service. Exercise the same builder for the linked chat, REST and MCP.

## Stage 4 — Rolls and checks (TASK-16464)

Status: Not Started

- [ ] Exercise seeded d20 and Fate rolls, conflicting keys, stale sequences and approval-required MCP actions. Verify an identical retry returns the same result.
- [ ] Reuse `DiceRoller` and `resolve_check` in RPGService. Expose the service through the RPG REST router and MCP module and regenerate the shared API contract.

## Stage 5 — Player experience

Status: Not Started

Follow the remaining task dependencies, one tested increment per feature. Start with the workspace, then character sheets, GM turns and encounters. Continue through summaries, custom systems, multiplayer and tabletop. Each has its own acceptance tests in Backlog. Design the shared ownership boundary before implementing multiplayer. Verify the complete browser flow against the server with a mocked model and two users.

ADR check — ADR required: yes. Docs/ADR/334-rpg-roleplay-link.md defines explicit consent and receipt ownership for linked turns.
