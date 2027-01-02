# ADR-345: RPG session continuation

**Status:** Proposed
**Date:** 2026-12-15
**Backfilled from:** not backfilled
**Decision owner:** RPG maintainers (proposed for review)
**Related task:** TASK-16517
**Related spec/plan:** [Gameplay](../Design/RPG-gameplay.md) and [implementation plan](../superpowers/plans/2026-12-15-rpg-gameplay.md)

## Decision

An RPG session owns an immutable version-zero starting state and an independent append-only event history. A caller may explicitly copy durable state from one owned, compatible session at its current version. Rebuild from the local starting state and committed events.

## Context

A campaign groups independent adventures. Players need continuity between play dates without changes propagating between sessions or copying unapproved proposals.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Always follow the most recent session | Concurrent adventures and alternate histories would overwrite the intended choice. |
| Replay the entire ancestral event log at each creation | Cost grows with every session and session-local history would need filtering on every hop. |
| Resolve a live parent link on reads | Later changes to an ancestor could change historical results. |

## Consequences

Retain version zero with the same durability as the event log. It cannot be pruned as a cache. A fresh session still starts empty. A continued session copies a selected subset once, records provenance, resets sequence numbers and uses the campaign's current rules references. Preserve owner, campaign, adapter and snapshot checks in one transaction. A rebuild repairs derived snapshots, not a lost starting state.
