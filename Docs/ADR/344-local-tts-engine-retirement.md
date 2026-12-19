# ADR-344: Retire local TTS engines after their last native operation

**Status:** Proposed
**Date:** 2026-12-14
**Backfilled from:** not backfilled
**Decision owner:** TTS runtime maintainers (pending review)
**Related task:** TASK-13906, TASK-13908
**Related spec/plan:** [Local TTS runtime reliability](../superpowers/plans/2026-12-14-tts-runtime-reliability.md)

## Decision

Within one event loop, local TTS adapters must separate removing an engine from lookup from destroying it: retire the live object once, reject stale acquisitions, and defer destructive cleanup until its last native call and stream cleanup finish.

## Context

A disconnected request may leave a thread generating speech. A strong reference prevents garbage collection but cannot prevent an eviction callback from explicitly closing a pipeline. Multiple cache keys can refer to that same pipeline. [ADR-011](011-audio-api-semantics.md) governs the public Audio API, not this internal lifetime.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Close at eviction or request cancellation | A worker or iterator can still be using the resource. |
| Serialize all providers or wait for cleanup inside the cache callback | Blocks independent engines and can deadlock reentrant registration. |
| Lock by request or model name alone | Aliases miss contention; unrelated instances unnecessarily block each other. |

## Consequences

The adapter tracks ownership by live identity. Detach only matching entries; a stale callback cannot evict a replacement. Mark retirement before yielding, retain a strong reference through teardown, and observe cleanup failures. No manager callback waits for an engine while holding a registry lock. The same-model load guard survives cancelled initialization; workers build privately and only the current caller publishes. The plan defines lock order and retry tests.

Eviction can precede actual memory release. A stuck native worker can delay retirement indefinitely. This does not promise process-wide coordination, hard termination, or changes to eviction selection or API behavior.

## Follow-up

Verify alias eviction, queued callers, late results and repeated cancellation in Stages 2–5 before considering acceptance. The Kokoro constructor timeout is independent.
