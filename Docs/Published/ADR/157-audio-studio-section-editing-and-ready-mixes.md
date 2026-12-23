# ADR-157: Keep section edits and Ready mixes in Audio Studio

- **Status:** Proposed
- **Date:** 2026-12-10
- **Backfilled from:** not backfilled
- **Decision owner:** Project maintainer
- **Related task:** TASK-16158
- **Related spec/plan:** [Audio Studio section editing with the AudioMass fork](https://github.com/rmusser01/tldw_server/blob/dev/Docs/Design/2026-12-10-audio-studio-audiomass-fork.md) · [Implementation plan](https://github.com/rmusser01/tldw_server/blob/dev/Docs/superpowers/plans/2026-12-10-audio-studio-audiomass-implementation-plan.md)

## Decision

Audio Studio owns each spoken section's versioned edit manifest, immutable audio artifacts and explicit Ready selection. A pinned AudioMass fork edits and renders one section at a time in the browser. Server Jobs assemble exports from the ordered mixes or generated takes selected for the sections included at admission.

## Context

Narration, Podcast and Briefing need waveform editing, effects and real multitrack mixdown. The current timeline stores basic clip placement and the server renderer concatenates structured source audio. AudioMass implements the editing behavior, but its standalone session bundles audio samples and has no concept of an Audio Studio owner, section, revision or export selection.

## Alternatives considered

| Option | Trade-off |
| --- | --- |
| Save AudioMass `.amss` files as the canonical session | Easy initial round trip. Arrangement changes duplicate source audio and the session loses its direct relationship to stored takes. |
| Store the same edit in the existing project-wide track and clip rows | Reuses the old surface at the cost of translating source offsets, crossfades and other state across two arrangement models. |
| Publish the newest rendered mix automatically | Saves one action. An experimental render can change the next project export without a release decision. |
| Reimplement waveform editing and mixdown as a React editor and server renderer | Deep integration comes with a larger implementation and the need to verify two sources of audible behavior. |

## Consequences

The browser owns interactive audio processing. The editor receives scoped audio bytes through the WebUI, while tldw owns storage, authorization, revision conflicts and lifecycle. Baked effects create derived audio. The version of each section's audio state advances independently of the project revision used by generation. Edits and regeneration preserve selected Ready audio until a user changes it. An untouched section can explicitly use a generated take. A queued export keeps its admitted artifact IDs and ordering. [ADR-003](003-jobs-vs-scheduler-default.md) continues to govern server export jobs.

The first release uses the browser to render edited sections. The server assembles the final WAV from committed mixes and selected generated takes. Inclusion is local to the export. Archived project audio stays accessible to its owner and counts toward quota until explicitly purged. Saved mixes remain available when editing is unavailable. Qualify browser memory use and playback-to-mix agreement before making the editor the default. The spec covers rollout and compatibility for older project-wide arrangements.
