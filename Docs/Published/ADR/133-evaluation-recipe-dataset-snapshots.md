# ADR-133: Capture approved evaluation recipe inputs at launch

**Status:** Proposed
**Date:** 2026-12-03
**Decision owner:** Evaluations maintainers
**Related task:** TASK-15721.2485

## Decision

Persist the ordered rows accepted by recipe launch validation alongside the dataset content hash in the same recipe run. Workers use this snapshot on every attempt. Historical runs with only a dataset ID may execute when the owner-scoped source still yields the recorded hash after applying the launch eligibility rule.

## Context

Recipes execute asynchronously. An owner may edit or delete a dataset after submitting a run. Synthetic rows become eligible after approval and promotion. A report and its reuse hash must describe the inputs actually sent to generation, judging or retrieval.

## Alternatives considered

Checking the live dataset hash for every run would prevent silent input changes but would cause newly queued work to fail after a legitimate source edit or deletion. Versioning all datasets independently would require additional lifecycle and storage management.

## Consequences

- The run stores a private copy of its eligible rows. Storage and worker read costs grow with the size and number of launched runs. The source dataset retains its existing deletion policy under [ADR-013](013-evaluations-deletion-lifecycle.md).
- Inline and stored sources share the existing run-metadata representation, with JSON persistence owned by the Evaluations database under [ADR-120](120-backend-aware-evaluations-persistence.md). The public representation of an ID-based run exposes the dataset reference and hash. Jobs carry the run ID, recipe ID and owner.
- Historical ID-only runs fail before provider work if the source is absent, belongs to a different owner, lacks a recorded hash, or has different eligible contents or ordering. Captured inline rows already belong to the run, including the older answer-quality inline form. Workers apply the eligibility filter to these rows. JSONB can normalize the textual representation of numbers such as signed zero, so workers hash only historical rows reloaded from a mutable source.
