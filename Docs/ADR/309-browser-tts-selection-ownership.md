# ADR-309: Scope browser TTS defaults and history to the account and server

**Status:** Accepted
**Date:** 2026-12-04
**Backfilled from:** not backfilled
**Decision owner:** Requester approved the V2 isolation correction
**Related tasks:** TASK-13140.1, TASK-13140.4
**Related spec/plan:** [TTS gateway V2 design](https://github.com/rmusser01/tldw_server/blob/dev/Docs/superpowers/specs/2026-09-10-tts-gateway-metadata-preferences-design.md), [implementation plan](https://github.com/rmusser01/tldw_server/blob/dev/Docs/superpowers/plans/2026-12-04-tts-gateway-v2-implementation-plan.md)

## Decision

Store browser-saved active TTS selections and backend history as one versioned,
atomic Settings record per authenticated account and server. Keep Playground
experiments in a separate record for that same scope. Use session-only selections
when no stable owner is available, and do not adopt unowned legacy selections.

## Context

Shared browser keys currently hold active backend, model, voice, and format.
Scoping only history leaves account B able to inherit account A's active choices
when the gateway is also available to B. A current authenticated account is not
evidence of who saved a legacy value. Splitting active selection and history into
different writes also allows an interrupted save to update only half the setting.

This is a rule for local interactive defaults, not reusable presets. [ADR-047](047-per-user-audio-preset-ownership.md)
continues to govern authenticated server-owned presets. [ADR-011](011-audio-api-semantics.md)
and [ADR-026](026-security-outbound-egress-and-ssrf-policy.md) continue to govern
Audio API and egress behavior. None is superseded.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Scope history and keep global active settings | An account with no history can still pick up another account's active selection. |
| Import unscoped settings at the first authenticated read | The current owner is known, but the legacy selection's owner is not. |
| Save every interactive change as a server-owned preset | Presets are reusable explicit configurations; making them store browser drafts would couple their lifecycles and require new server writes. |

## Consequences

- Commit the Settings selection and history together under a verified owner and
  revision. Reject conflicting saves instead of overwriting a newer record.
- Runtime defaults come from the current owner or built-in defaults. Explicit
  request overrides, persisted jobs, and reusable presets are unaffected. Old
  global TTS selections will need to be chosen again in the correct account.
- Persist no credentials. Retire pending operations on an authority change and
  clear the owner's records on explicit removal. Ordinary switching retains the
  old owner's history for when they return. Removal leaves an empty revision
  marker, so a tab with an earlier, absent snapshot cannot recreate the record.
- Gateway recents follow the same boundary. Browser-only settings outside the
  TTS selection and cross-device synchronization are outside this decision.

## Verification

Stage 3 verified two accounts with the same allowed models, two server URLs,
Settings discard and Save, a competing save in another tab, and owner-guarded
pending reads, writes, and speech jobs. Both records round-trip independently.
