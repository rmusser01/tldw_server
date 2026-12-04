# ADR-121: Persona video packs require a reviewed raster fallback

**Status:** Proposed
**Date:** 2026-12-04
**Decision owner:** Persona Visuals maintainers
**Related task:** TASK-15058.1
**Related spec:** [Persona ambient companion and transparent-video visual packs](../superpowers/specs/2026-08-23-persona-ambient-companion-transparent-video-design.md)

## Decision

Store transparent video as a `video_clips` v1 renderer under the existing Persona Visual pack envelope. Each reviewed revision carries a complete strict `sprite_frames` v1 fallback and a non-animated PNG selection for every built-in state.

## Context

Browser codec support does not guarantee alpha compositing, and accessibility settings may rule out motion. The browser needs a reliable visual while authenticated video is loading or unavailable. The existing Buddy engine and Chatbook both rely on the current raster contract.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Activate video-only packs | Unsupported browsers, decoder failures and reduced-motion settings could leave the Buddy without artwork. |
| Add video fields to the sprite manifest | Consumers with strict sprite validation could no longer import it. |

## Consequences

The renderer presents raster first and upgrades to authenticated silent video after a browser alpha probe and a presented frame. The engine retains semantic state and movement authority. Chatbook export projects the reachable raster fallback into the current format. Local conversion uses owner-scoped storage and Jobs under ADR-003, ADR-020, ADR-080 and ADR-094. Publication creates an inactive revision for separate activation, and default source cleanup follows durable publication and Job completion.
*** Update File: Docs/ADR/README.md
@@
 | [ADR-120](120-backend-aware-evaluations-persistence.md) | Accepted | Keep Evaluations persistence backend-aware with SQLite TEXT, PostgreSQL JSONB, and DB-owned JSON conversion for primary CRUD. |
+| [ADR-121](121-persona-video-packs-require-reviewed-raster-fallback.md) | Proposed | Require a reviewed raster and static fallback for each activated Persona video-pack revision. |
