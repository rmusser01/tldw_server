# ADR-343: Signed Personal Context purge authority

**Status:** Accepted
**Date:** 2026-12-04
**Backfilled from:** not backfilled
**Decision owner:** Requester, current-dev purge integration
**Related task:** TASK-13164
**Related spec/plan:** `Docs/superpowers/specs/2026-09-02-personal-context-ongoing-sync-design.md`

## Decision

Authorize signed delete-everywhere requests in addition to the existing
confirmed server deletion endpoint. The device signature covers the exact
dataset, device, request ID, expected manifest version, expected purge
generation and idempotency key. Verify it against the registered key of the
currently authorized linked device and the key fingerprint from its reviewed
bootstrap. Ambiguous or replaced bootstrap custody cannot authorize signed
erasure. Only that explicit control endpoint
can submit a signed deletion to the canonical owner. Ordinary ingress
cannot authorize erasure.

## Context

TASK-13169 restricted physical cleanup to the original confirmed endpoint.
That restriction remains the boundary for ordinary Sync and background
workers. On 2026-12-04 the requester approved adding explicit signed-device
authorization while porting the earlier qualified purge implementation
to current dev.

## Alternatives considered

| Option | Reason |
| --- | --- |
| Confirmed server deletion only | Cannot provide device-originated delete-everywhere. |
| Let ordinary Sync tombstones authorize cleanup | A data mutation lacks the exact request and device authorization. |

## Consequences

The canonical owner commits the generation fence, content-free request
receipt and one barrier before success. Stale lineage requires fresh user
confirmation. Exact committed retries may finish the original operation.
Signed purge retains the earlier requirement that every eligible replica
sign an acknowledgment of the exact barrier before signed Sync history is
shredded. Non-revoked replicas that cannot provide the control ACK must be
upgraded or revoked before accepting a new signed request. The exact purge
control ACK may resume the already authorized request; an ordinary
receipt, pull or ACK does not confer erase authority.
Existing confirmed server deletion keeps its current cleanup behavior.

A linked device that stays offline without being revoked therefore keeps the
old encrypted Sync history on the server indefinitely; there is no timeout.
Revoking the last device that still owes an acknowledgment finishes the
cleanup. If that attempt is interrupted, the owner's typed confirmation on the
confirmed deletion endpoint, or an exact retry of the signed request, resumes
it. Neither can bypass an active device's missing acknowledgment. Once no
active device owes one, each attempt relays for up to five seconds, so after a
very long history or on an overloaded host either may be needed more than once;
it then reports `personal_context_purge_retention_pending`. The revocation
response itself does not say that cleanup is still pending; only the server log
does.

Ordinary ongoing Personal Context Sync remains v0.

Signed cleanup currently qualifies one retained Sync binding, including a
binding archived after authorization. A profile with multiple retained
bindings must use confirmed server deletion. It cannot receive an
incomplete signed delete-everywhere receipt.
