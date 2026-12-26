# ADR-346: Explicit RPG context for saved character turns

**Status:** Proposed
**Date:** 2026-12-15
**Backfilled from:** not backfilled
**Decision owner:** RPG and Character Chat maintainers (proposed for review)
**Related task:** TASK-16524
**Related spec/plan:** [Gameplay](../Design/RPG-gameplay.md) and [plan](../superpowers/plans/2026-12-15-rpg-gameplay.md)

## Decision

Keep a session's optional chat link on the owner-scoped RPG row. Require an explicit matching session on each saved character completion before sharing committed state with a model. Retain the session ID with the native completion receipt. Accept structured interpretations of that saved reply as pending proposals.

## Context

A conversation may be used outside the game. Users should control exactly when gameplay data reaches a provider. The native character store owns the conversation, behavior, history fences and retries.

## Alternatives considered

Inferring the latest session for a chat makes provider disclosure ambiguous. Treating generated text as commands removes human review. Copying the transcript to the RPG database duplicates history.

## Consequences

Clients opt in separately on each turn. RPG context is bounded and enters prompt accounting without changing the stored action. Unlinking prevents new context dispatch and proposals. Earlier replies remain chat history. A reply already dispatched can still finish after unlinking.
