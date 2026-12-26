# ADR-294: Reserve conflict resolution identities before product projection

**Status:** Proposed
**Date:** 2026-12-11
**Backfilled from:** Not backfilled
**Decision owner:** Sync maintainers, proposed for review
**Related task:** TASK-15721.1466
**Related contract:** [Sync v2 conflict resolution](../API/Sync_V2_M1.md#post-apiv1syncconflictsresolve)

## Decision

Before projecting an ordinary conflict resolution into a separate product database, Sync commits the authenticated request fingerprint and reserves each planned envelope’s client ID, device sequence and object in the dataset. Finalizing the source conflict and publishing the accepted journal entries remain one fenced Sync transaction. A matching retry may reuse its reservation. Other writers can target the object after finalization and continue to use other objects during recovery.

## Context

Notes can commit a renamed copy or a paired Notes/provenance deletion immediately before Sync loses the process, its connection or the product commit acknowledgement. Rolling back the Sync transaction leaves a live product change. A competing resolver or an ordinary push could then consume the original envelope’s journal keys or overwrite the copy before its owner can record the result.

Older conflict claims stored only action, device and notes. Previously appended envelopes can be identified when the authenticated retry, source order, full envelope and competing attribution all agree. Ambiguous histories and device-less shared decisions lack enough persisted information to establish ownership.

## Alternatives considered

| Approach | Consequence |
| --- | --- |
| Release reservations after a timeout or a failed checkpoint | Another request can apply a second result after the first product write committed. |
| Hold only the Sync transaction during projection | A process exit can discard the Sync claim after the product has committed. |
| Reserve only the submitted client ID | A competing request can consume its device sequence or its target under another client ID. |

## Consequences

The reservation stores an immutable digest and journal identifiers. It also covers server-generated companion envelopes. An authenticated exact retry can finish after a restart. A proved first-attempt refusal or product rollback can release a fresh reservation. Lost acknowledgements and earlier admissions keep the decision recoverable under its original identity. Native storage upgrades leave legacy identities unknown until a guarded retry can establish them.

The reservation relies on every active Sync writer using the upgraded common journal path. Stop older writers before permitting new writes during deployment.

Personal Context keeps its existing canonical receipt and exchange-proof flow. [ADR-034](034-durable-server-origin-sync-mutation-batches.md) continues to govern server-origin mutation batches.
