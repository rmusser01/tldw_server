# ADR-121: Native Chat Asset Byte and Quota Lifecycle

**Status:** Accepted
**Date:** 2026-09-27
**Preserved from:** the approved branch-local ADR-056 at `8dbb91a978`. Renumbered because `dev` already assigns ADR-056 to Resource Governor.
**Backfilled from:** not backfilled
**Decision owner:** Requester, approved the written specification on 2026-09-27 and requested the additional issues review completed in the linked review record
**Related task:** TASK-13261.12
**Related spec/plan:** Docs/Design/2026-09-27-native-fork-storage-asset-lifecycle-design.md

## Decision

Own native retained file bytes through generation-fenced candidates and conversation
claims, reserve them once through the existing quota authority, and complete physical
cleanup only after guarded removal and idempotent quota release are verified.

## Context

ADR-050 gives receipts and closing workspaces durable ownership, but the merged
groundwork cannot yet adopt claims, verify physical writers, reserve quota or close
erasure correctly. Logical chat deletion and physical cleanup are separate operations.
A lost response, process crash or competing publisher must not recreate removed bytes,
free an unknown charge or make an erased operation key usable again.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Commit chat rows, then copy files | A committed child can refer to absent/unverified bytes |
| Reuse only the blob GC lock | Existing writers do not take it and can publish after cleanup |
| Put a second native allowance in ChaCha | It splits user/team/org quota authority and permits double counting |
| Hold a distributed transaction across chat DB, AuthNZ and filesystem | Existing stores do not provide that atomicity; locks would span slow external work |
| Wait for files on every ordinary delete | It conflicts with the requester's approved immediate logical deletion and retry semantics |
| Complete explicit erasure after SQL deletion | It leaves native files, pending writers and quota work unverified |

## Consequences

- Child graph, claims, references and committed receipt publish atomically in ChaCha.
- File preparation/removal, quota calls and Jobs delivery stay outside chat transactions.
- All native publishers and cleaners share a stable candidate I/O guard plus DB fences,
  bounded transfers and a verified physical authority; foreign or missing roots cannot
  certify cleanup. The initial topology uses one authoritative host per local root.
- References have mutually exclusive file, embedded DB-image or unavailable backing;
  only file candidates use native quota and physical cleanup.
- Native reservations use the existing configured user/team/org allowance; summaries
  combine legacy-exclusive usage and fresh native charges once.
- Ordinary permanent deletion removes the chat immediately and preserves durable cleanup.
  Explicit chat erasure fences older admissions and waits for verified cleanup,
  including inherited local chat sync-log and chat-macro execution content copies.
  Durable epoch orchestration survives closure-before-purge and DSR-ack crashes.
- Jobs execute retries; durable candidate/claim/intent state survives failed job delivery.
  Authorized retries advance delivery identity when existing Jobs retries are exhausted.
- Retired quota pools retain allocation authority for settlement; released-key
  tombstones remain permanent after settlement.
- Compatible chat writers must be drained/upgraded together before erasure cutover;
  old writers and rollback cannot ignore active lifecycle records.
- Existing legacy quota races and bounded temporary peak disk usage remain explicit limitations.
- ADR-049 and ADR-050 remain governing decisions, with unchanged accepted rationale.
- Public fork/retention capabilities, Sync enrollment and client parity require separate proof.

## Follow-up

Prepare three implementation increments with independent transaction, physical/quota
and destructive-recovery acceptance gates. The additional design review at
Docs/Reviews/CHATBOOK_H2_NATIVE_LIFECYCLE_DESIGN_REVIEW_PASS3_2026_09_27.md records the resolved source-grounded findings; acceptance of this decision does not
qualify runtime behavior.
