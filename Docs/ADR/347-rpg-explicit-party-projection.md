# ADR-347 — Separate shared play from the GM's private RPG session

**Status:** Proposed
**Date:** 2026-12-15
**Backfilled from:** not backfilled
**Decision owner:** RPG and AuthNZ maintainers (proposed for review)
**Related task:** TASK-16515
**Related spec/plan:** [Gameplay](../Design/RPG-gameplay.md) and [plan](../superpowers/plans/2026-12-15-rpg-gameplay.md)

## Decision

Keep the owner as GM. Grant an existing account access to one campaign session as a player with specific actor IDs or a spectator with no write rights. Joining requires the authenticated account and the GM and session IDs. The IDs do not grant access. Continuing a session does not copy grants.

Return a dedicated shared representation containing public messages, assigned or publicly identified actors, limited turn information and any explicitly shared board. Keep original state, event history, chat, rule sources, model prompts, tools, proposals and recaps in the owner-only service. Recheck membership within the owner database transaction for every player action including a retry. Serialize membership changes and action admission against the same campaign row. Use the session cursor for conflicting actions.

## Context

Per-user IDs can collide. A player needs to act alongside another person without reading the GM's private material. RPG documents and messages can contain arbitrary user keys.

## Alternatives considered

Passing the owner's service to ordinary session handlers exposes unrelated private fields. Copying campaigns into each member's database complicates revocation and leaves divergent histories.

## Consequences

A player can see that the event cursor changed even when the event is private. Previously displayed text cannot be recalled after revocation. Polling clients discard data after a failed access check. The owner must explicitly grant access for each new session. Granting access does not send any notification.
