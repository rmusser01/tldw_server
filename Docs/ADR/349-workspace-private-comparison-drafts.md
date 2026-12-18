# ADR-349: Keep Disagreement Explorer drafts private to the workspace owner

**Status:** Proposed
**Date:** 2026-12-17
**Backfilled from:** not backfilled
**Decision owner:** Research Workspace owner, pending review
**Related task:** TASK-16547 under TASK-16534
**Related spec/plan:** [Structured drafts](../Design/research-workspace-structured-drafts.md) · [Phase 3 implementation plan](../superpowers/plans/2026-12-17-disagreement-explorer.md)

## Decision

Store comparisons as private, versioned children of the native ChaCha workspace, with stable identifiers, immutable evidence references and reversible owner edits. Keep them outside portable Studio artifacts and the Claim Ledger's review authority.

## Context

The existing `compare_sources` output is a Markdown synthesis. [Studio Sync](../../tldw_Server_API/app/core/Sync_Contracts/research_studio.py) accepts it as a portable artifact, limits its structured fields and recognizes it for history. Placing a private position or reviewer explanation in its text could leak it through otherwise valid transfers. The [Claim Ledger](348-workspace-claim-review-authority.md) binds verification and approval to saved table occurrences. A comparison may begin with no saved table and include two supported positions that disagree.

## Alternatives considered

| Option | Tradeoff |
| --- | --- |
| Extend the portable artifact types and schema immediately | Requires coordinated old-reader, Sync, restore, redaction and recipient changes before a first private comparison. |
| Store corrections in Media claims, clusters or ledger decisions | Changes the meaning of a local correction for unrelated documents, runs or authors. |
| Keep browser state or Jobs results as the only copy | Cannot reliably reopen across devices, resolve concurrent edits or erase private reasoning with the workspace. |
| Separate private workspace collection | Preserves the existing transaction, owner and deletion boundary. Requires migrations, a dedicated API and explicit recovery tests. Preferred. |

## Consequences

- Resolve the authenticated owner and workspace lifetime on every operation. Force PostgreSQL row security on each new private table. Use the matching owner DB, scope and composite keys in SQLite. Never grant access through a shared workspace, an identifier, a job receipt or a transferred file.
- Bind each version to a selection manifest and policy revision. Persist derived positions and locators privately. Rehydrate quotes from authorized live documents. Revalidate before provider calls, installation, reads, edits and handoffs. Revocation withholds the affected private result. A new run needs new proof.
- Preserve the machine grouping and label beside reversible owner corrections. Only a matching expected revision can advance the head. A recheck cannot overwrite a concurrent correction. No correction or later brief reference constitutes a human claim approval.
- Exclude comparisons, staged work, reasons and operation receipts from generic artifact history, Sync, restore, clone, export, Chatbooks and shared views. Keep only in protected owner backups. Invalidate restored comparison heads pending fresh verification. Soft deletion closes reads and jobs. Hard deletion or account purge cascades private children. Late callbacks cannot recreate them.
- Phase 3 covers comparisons only. A durable brief format, cross-owner access or publication requires a separate decision. Existing [history](165-studio-artifact-history.md) and [text snapshots](166-studio-text-history.md) remain unchanged.

## Follow-up

Review the [ownership and lifecycle proposal](../Design/research-workspace-structured-drafts.md#private-versions-and-corrections) before authorizing migrations or exposing routes. Validate the exact workspace key on both engines, membership and erasure paths, restored backups, non-owner access and rollback. Until accepted, the schema and API remain proposals.
