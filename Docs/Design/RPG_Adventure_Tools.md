# Adventure tools for RPG sessions

TASK-16928.12–.16 extend the solo adventures and campaign progression branches. The review workflow uses existing ingested media, owner-only commands and immutable event history. A separate content database would require its own lifecycle and consistency checks. Passing entire documents to search would expose hidden passages before filtering.

## Import and disclosure

Select a document already processed by Media. Read the owner's current text and create a bounded preview with typed sections, excerpts and line references. Require a positive review step and a visibility choice for every retained item. Check the source revision again when publishing. A publication is an independent reviewed copy. An unpublished preview never enters gameplay or narration.

Keep private, undiscovered and disclosed content separate. Shared access must be checked on each read, before ranking. Use only disclosed entries in linked roleplay. Keep source metadata private and use safe section references for players. The owner controls later discoveries. No part of a document executes commands.

## Travel and encounters

The atlas is independent of the tactical board. Track an ordered route from the party's current position, charge terrain costs, reject impassable moves and persist discoveries, waypoints and notes. Only the known view reaches the party. Use explicit, server-validated encounter actions and adapter checks. Persist the resolved outcome with its cost so replay never rolls twice. A GM can direct enemies. Preserve freeform play outside automation.

## Checkpoints

Keep current-head continuation unchanged. A distinct owner command selects a historical snapshot and starts an independent session at version zero. Preserve source identity, roll evidence and chat provenance without inheriting a live chat or inviting the source party.

## ADR assessment

[ADR 345](../ADR/345-rpg-session-continuation.md), [ADR 346](../ADR/346-rpg-roleplay-link.md) and [ADR 347](../ADR/347-rpg-explicit-party-projection.md) govern continuation, linked context and shared projections. The first four tasks extend these decisions. Historical branching adds a durable restoration rule and requires a separate proposal in ADR 348.

### Import reference

In Adventure library enter a Media ID, choose Preview adventure and classify each excerpt as omitted, GM only, hidden, players or table. Use clear headings such as `## NPCs`, `Map`, `Encounter`, `Treasure`, `Objective` or `Scene`. Plain prose defaults to a scene. Map references use text supplied by ingestion, including captions. This parser does not extract image pixels. The limit is 750,000 text characters, 500 preview sections and 100 published sections within the existing 64 KiB event limit. Publishing again replaces the selected document's previous edition.

Both `GET /sessions/{id}/adventure/preview?media_id=…` and `POST /sessions/{id}/adventure` live under `/api/v1/rpg`. The write accepts a revision, media ID, expected event sequence and reviewed section indexes and visibility. An exact retry with the original key recovers the committed sections even after the Media source changes. Re-read after a source conflict. If another tab has changed the session, start a fresh review or reopen the waypoint before saving. Contract artifacts follow [ADR 069](../ADR/069-frontend-api-contract-package.md).

### Discovery and search

In a reviewed passage, change Visible to when the party discovers a fact. Players see player and table excerpts. Spectators and the linked AI receive table excerpts only. Search runs on the current projection with section type and line number, without source identifiers. Withdrawing a passage affects future reads. Already seen or quoted text cannot be recalled. Linking the original media separately as rules, including through a collection, excludes the entire source from rules retrieval while its reviewed edition is in the session.

### Regional atlas

Create one 2–20 by 2–20 region per timeline with an open northwest corner. Coordinates on screen start at 1. Events use zero-based x and y. Each orthogonal step costs 1 for plains, 2 for hills or 3 for water. Walls block movement. Travel commits up to 100 steps atomically, revealing visited cells, saving the last route and accumulating distance cost. Edit waypoints to annotate a square. Players and spectators see only explored terrain and explicitly shared annotations on explored cells. The GM sees the full map and controls travel. Continuing a session retains the region, separately from combat.

### Tactical actions

On an active encounter, place combatants on the tactical board and give each a character sheet. In Tactical actions the GM controls the current actor, including enemies. The first resolved action locks free board edits and movement until the encounter ends. Manual turn management remains available for passing, ending combat and adjudication. A move travels one open orthogonal square. Strike reaches one square. Shoot reaches four on an unobstructed row or column and consumes one `ammo` even on a miss. Add a resource named `ammo` on a built-in sheet, or set Current ammo and Maximum ammo on a homebrew sheet. The target and attack attribute reset when the turn changes. Stunned, incapacitated or unconscious actors cannot act. Rooted, restrained and immobilized actors cannot move.

This is a lightweight combat profile using each adapter's existing checks. Choose a sheet attribute. The server uses DC 12 on either d20 adapter, target 2 on Fate, or the floor of the expected unmodified dice total for the pinned homebrew comparison. A hit spends one HP, Fate point or custom point. An exhausted target becomes unavailable. This profile omits full rulebook damage, armor, critical and stress mechanics.

`POST /api/v1/rpg/sessions/{id}/combat` takes the expected event sequence, actor ID, action and either zero-based coordinates or a target ID and attribute. A single `combat.resolved` event holds the original outcome. The existing roll receipt transaction protects against rerolls and double spending on retries. Rebuild uses the stored outcome.

### Historical checkpoints

Under Continue in new session choose Branch from a checkpoint and enter a snapshot version, including zero. This is a snapshot version, which may differ from the event count. Owner session creation accepts `branch_from: { session_id, expected_snapshot_version }` instead of `continue_from`. The original remains intact. Only deliberately granting access shares the new session. It starts from durable gameplay and the checkpoint's original rolls, with no session-local notes, table transcript, pending changes or live chat.

[Proposed ADR 348](../ADR/348-rpg-historical-branches.md) records the transaction and provenance requirements. The initial snapshot's `diagnostics.branched_from` identifies the source session, version and event cursor. It distinguishes the linked conversation recorded when the snapshot was written from the source's link at branching. Legacy checkpoints may lack a recorded link.
