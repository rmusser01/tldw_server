# ADR-332: Compare two saved Studio versions with one shared set of demonstrations

**Status:** Proposed
**Date:** 2026-12-14
**Backfilled from:** not backfilled
**Decision owner:** Prompt Studio maintainers, pending review
**Related task:** TASK-16162 in the tldw_server backlog
**Related spec/plan:** `Docs/Design/2026-12-14-prompt-studio-saved-version-ablation.md` and `Docs/superpowers/plans/2026-12-14-prompt-studio-saved-version-ablation.md`

## Decision

Use a separate, opt-in `studio_ablation_v1` protocol in one recoverable Studio optimization to compare two saved versions with and without identical training examples, and recommend a change only from complete, committed evidence with one strictly better winner.

## Context

[ADR-154](154-prompt-studio-held-out-bootstrap-scoring.md) proposes a single bootstrap candidate and two sides per case. A pair cannot isolate an instruction change from an example change. Two versions can also collapse different inputs to the same model request. Splitting on only the original can leak training material into the rewrite's evaluation.

## Alternatives considered

| Option | Tradeoff |
| --- | --- |
| Run two ordinary bootstrap jobs | Each may choose different groups and examples. Jobs can finish or be cancelled independently. |
| Generate the rewrite inside the optimization | Introduces an additional model decision and loses the reviewer's selected comparison. |
| Extend the existing pair with optional sides | An old reader can interpret partial evidence as a valid two-way recommendation. |

## Consequences

Freeze both sources, their rendering and grading contracts, one deterministic partition and one ordered demonstration set. Reject ambiguous duplicate groups across either renderer. Persist two enhanced children and four outcomes per case under the existing Jobs lease. Only the authorized detail carries case-level evidence. Keep earlier paired snapshots, reports and retries readable under their original protocol.

This doubles clean held-out inference relative to one pair. Preview the count and the actual examples before launch. Keep the original on a tied lead, incomplete evidence, cancellation or loss of authority. Choosing another saved version remains a separate user action.

## Evidence ownership and version lifecycle

Require a fresh approval of the exact proposed training pairs bound to the launch. Preserve immutable capture evidence across edits. Resolve effective inputs under both renderers and keep both task digests compatible with paired scoring. Freeze only settings the adapter actually honors.

Give each experimental child a distinct name scoped to optimization UUID and role, preserving family and parent links without advancing the ordinary name’s edit history. Retain children after cancellation until explicit deletion. Selection in Compare has no publication effect.

Bind each run to the optimization UUID, protocol, role, case, prompt and preview digest. Verify this binding and the durable grade even on redelivery. Record provider success separately from successful grading. Keep recovery receipts account-scoped and summaries redacted, including run-history lists and exports. Disclose output truncation. Bound snapshots and mutable state separately and measure checkpoint costs before committing to a storage layout. Evidence labels, resource comparisons and interaction prose are descriptive only.

## Storage for immutable inputs

Keep the admission receipt, mutable checkpoint and summary on the optimization. In SQLite, insert each new four-way snapshot into `prompt_studio_ablation_snapshots` in the same transaction. Match both the optimization ID and UUID on read. Remove the snapshot on hard deletion. Keep reading earlier inline snapshots and leave paired jobs unchanged. In PostgreSQL keep the snapshot on the existing row under its row-level security policy. Both paths use the same bootstrap repository.

A near-limit SQLite experiment wrote 8,187,904 bytes of WAL page data for a single checkpoint when the snapshot shared the row. Separate storage prevents those repeated writes. The cost is an additional read when reconstructing a full experiment. Keep the snapshot table during rollback and finish existing jobs using compatible workers.

## Follow-up

Verify the two database backends under [ADR-055](055-prompt-studio-db-single-implementation.md), the family rules in [ADR-153](153-prompt-studio-reviewed-case-provenance.md), old-client behavior and recovery across worker attempts before enabling new submissions.
