# ADR-293 · Atomic ordinary changes during workspace soft deletion

**Status** Accepted

**Date** 2026-12-11

**Decision owner** Requester, workspace deletion policy decision

**Related task** TASK-15721.1450

**Related decision** [ADR-050, owner-fenced native chat fork storage](050-native-chat-fork-storage-lifecycle.md)

## Decision

Commit the admission fence before enumerating workspace chats. Process protected native-fork and startup-receipt chats first, preserving independently committed child mutations on retry. Commit ordinary message and conversation tombstones, associated sync changes, deck and quiz detachment, and the workspace soft deletion in one transaction.

## Context

A failed final workspace write previously left ordinary chats and messages in Trash while the workspace remained visible. Protected chats have a separate lifecycle. Their creation receipts survive deletion, and a failed protected cascade can resume from a previously committed message page.

## Alternatives considered

| Approach | Consequence |
| --- | --- |
| Commit every child independently | A version conflict or storage failure can partially delete ordinary work. |
| Hold one transaction for all children | A protected operation lock could be acquired under the workspace lock and a failed protected pass would discard its committed retry progress. |

## Consequences

A failed delete leaves admission closed. In a mixed workspace, the next attempt skips already deleted protected children and retries ordinary changes together using the current workspace version. Sharing cleanup runs after a successful workspace deletion. A large ordinary workspace holds a write transaction for the duration of its ordinary cascade.
