# Restore Jobs regression probes (TASK-16181)

Test-only follow-up to the TASK-15696 baseline. No completion routing,
runtime, schema, timezone or parallel-collection changes. ADR required: no;
preserve [ADR-058](../../ADR/058-jobs-completion-row-identity.md) and
[ADR-094](../../ADR/094-jobs-resource-admission-and-domain-publication.md).

## Stage 1: Confirm the failures
**Goal:** Reproduce all twelve cases on the unmodified dev source.
**Success Criteria:** Every failure matches the diagnosed contract change.
**Tests:** SQLite and real PostgreSQL release, SLA, owner, lock and recovery nodes.
**Status:** Complete

## Stage 2: Restore discriminating assertions
**Goal:** Exercise an eligible stored deadline, real job identities, independent
owner keys and replay, and the current lock and reconciliation helpers.
**Success Criteria:** The original failure paths execute, including legacy null
UUID rejection, lock timeout and one missed reconciliation. Stop for any
product defect instead of changing production behavior.
**Tests:** The twelve nodes plus same-owner, archive and signed-shift controls.
**Status:** Complete

## Stage 3: Qualify the test-only change
**Goal:** Rule out regressions and review the full change independently.
**Success Criteria:** No new failures, skips or security findings; document
baseline skips separately. Keep the timezone/collection follow-up independent.
**Tests:** Both full Jobs marker selections, optional outbox/SSE and PG stress,
Ruff, scoped formatting, compile, Bandit delta, task ID/format and whitespace.
**Status:** In Progress
