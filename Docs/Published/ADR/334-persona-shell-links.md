# ADR-334 — Link Persona reactions to one open character chat

**Status:** Accepted
**Date:** 2026-12-15
**Decision owner:** TASK-16459 implementation session
**Related task:** TASK-16459
**Related spec/plan:** [Shell adapter](https://github.com/rmusser01/tldw_server/blob/dev/Docs/superpowers/plans/2026-12-14-persona-shell-character-emotes.md)

## Decision

The authenticated owner can explicitly choose a Persona with approved artwork for reactions on one open character chat. Keep the link in memory in that view. Require a fresh authenticated conversation read matching the bound character and an owner-scoped Persona read. Use a new generation on every link, including relinks to the same Persona.

## Context

The selected assistant, an independent Buddy and a character chat have distinct owners and lifetimes. Reusing an attachment or assuming an actor from a matching name can deliver expressions to the wrong view. Preserve [ADR-046](046-persona-live-conversation-and-voice-runtime.md), [ADR-049](049-chat-history-selection-ownership.md), [ADR-050](050-native-chat-fork-storage-lifecycle.md) and [ADR-149](149-persona-video-packs-require-reviewed-raster-fallback.md).

## Alternatives considered

A server-stored preference would require cross-device revocation, deletion handling and a new storage contract. A per-view choice supports immediate unlink without a new persistence layer.

## Consequences

Discard the link on leaving the chat, owner or credential change, unlink or view teardown. A fork requires its own verified snapshot address and fresh choice. A hidden view, replaced pack or superseding independent Buddy cannot inherit pending delivery. Keep all reactions decorative, bounded by one second to start and two seconds on screen. Live, manual, safety, interaction and accessibility constraints retain precedence. Provider sharing requires separate consent under [ADR-333](333-visual-state-tool.md).
