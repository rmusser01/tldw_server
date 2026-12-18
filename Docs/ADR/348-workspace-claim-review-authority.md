# ADR-348: Keep Claim Ledger reviews private to the native workspace owner

**Status:** Proposed

**Date:** 2026-12-17

**Backfilled from:** not backfilled

**Decision owner:** Research Workspace maintainer, pending review

**Related task:** TASK-16537

**Related spec/plan:** [Phase 2 storage design](../Design/research-workspace-claim-review.md) · TASK-16534, Stage 2A

## Decision

Store each owner's verification runs and append-only review decisions in private ChaCha tables bound to a specific native Studio card, saved version and checked occurrence, and derive their current applicability on the server.

## Context

An author approves “Output: 13%” in a saved table. A later draft changes the header to “Error rate”, a transcript is replaced under the same Media ID, or another client restores an earlier version. Matching the text or row number would let the old approval describe a different fact.

Today the [artifact write routes](../../tldw_Server_API/app/api/v1/endpoints/workspaces.py) accept review and version metadata from clients. [Studio history](../../tldw_Server_API/app/core/DB_Management/research_studio_history.py) can restore a prior draft into a new native version. A deleted card's ID can be used again. [The verifier](../../tldw_Server_API/app/core/Claims_Extraction/artifact_verification.py) generates claim IDs within a run. None of those values independently proves who reviewed what.

The native workspace is the place where a write can check the current card and source associations, append a decision and store its replay receipt together. Jobs and Media may live in separate databases.

## Alternatives considered

| Option | Tradeoff |
| --- | --- |
| Embed approvals in artifact metadata or portable history | Easy to display, but callers can supply the fields, ordinary saves advance versions, and restore or exchange could replay private judgments. |
| Reuse Media claim reviews directly | Existing review queues and logs refer to extracted Media claims. A source claim can occur in many outputs with different headers, evidence and reviewers. There is no atomic native card check. |
| Keep the result on a Job or in the browser | Useful for progress or display. Job expiry, browser resets and independent tabs make either an unreliable record of human decisions. |
| Separate private records in ChaCha (proposed) | Adds two migration paths and explicit cleanup. Supports atomic owner decisions and preserves existing artifact, history and review semantics. |

## Consequences

- Only the authenticated native owner can review. Machine findings, human actions and whole-output review state remain distinct. A supported occurrence also needs complete coverage and current authorized evidence for approval.
- Existing reports remain readable. The first trusted run rechecks the saved input. No legacy or imported approval is promoted. New native versions start pending. A targeted check on the same version may link unchanged occurrences to prior decisions with explicit provenance.
- Jobs owns execution and cancellation. Only an exact completed attempt can supply new findings. A guarded ChaCha transaction installs them once. A failure, cancellation or stale result cannot displace a valid run. Media freshness is revalidated on use because no cross-database transaction is assumed.
- Owner history stays local to the authoritative server. Sync, restored snapshots, generic exports, shared views and clones carry no review authority. A private worksheet can describe decisions. It cannot grant access or publish content.
- Hard deletion erases associated private records. Loss of access closes reads and actions. Protected backup recovery needs a fresh check before use. The design specifies retention, rollback and the limits of recovering historical evidence.

This extends [ADR-145](145-research-workspace-calm-ia-evidence-integrity-and-server-first-persistence.md), [ADR-165](165-studio-artifact-history.md) and [ADR-166](166-studio-text-history.md). It preserves [Jobs completion identity](058-jobs-completion-row-identity.md), [domain publication boundaries](094-jobs-resource-admission-and-domain-publication.md) and [workspace deletion ordering](293-ordinary-workspace-soft-deletion.md). No accepted decision is superseded.

## Follow-up

Review [the proposed defaults and implementation gates](../Design/research-workspace-claim-review.md#owner-decisions) before registering migrations. This proposal grants no publication rights and changes no runtime behavior.
