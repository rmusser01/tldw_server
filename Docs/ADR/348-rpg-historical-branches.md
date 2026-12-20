# ADR-348 — Historical RPG checkpoint branches

**Status** Proposed

**Date** 2026-12-20

**Decision owner** RPG maintainers

**Related task** TASK-16928.16

**Related design** [Adventure tools](../Design/RPG_Adventure_Tools.md)

## Context

[ADR 345](345-rpg-session-continuation.md) protects a continuation against an outdated source. A GM may instead want to explore a different outcome after a later turn has already committed. Updating source history in place would invalidate receipts, recorded rolls and other players' views.

## Decision

Offer an explicit historical branch mode on owner session creation. Reject simultaneous continuation and branching. In the creation transaction, validate the owner, campaign, adapter and immutable source version. Only continuation requires that version to remain current.

Initialize the new session at version and event sequence zero. Copy durable gameplay and original roll evidence. Keep the source session, source version, event cursor and chat references in private starting diagnostics. Record the link at snapshot creation separately from the link at branch creation. A missing historical link on a legacy snapshot cannot be inferred from a current link.

Apply [ADR 346](346-rpg-roleplay-link.md) and [ADR 347](347-rpg-explicit-party-projection.md). The branch has no chat binding, table messages, session-local notes, pending proposals or inherited grants. Rebuild starts with its own version zero. Future events in either session are independent.

## Consequences

A retry with the same intent returns the same session. The original session stays playable, including for existing participants. Branching requires a retained checkpoint. A missing version fails without substituting the latest version. No live dependency on the source or its chat is needed to play the branch.
