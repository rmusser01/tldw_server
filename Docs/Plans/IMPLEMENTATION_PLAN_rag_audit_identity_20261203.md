# RAG audit identity collisions — TASK-13260.278.18.83.125

Frozen Windows evidence: run `47175053907`, job `144555948772`, exact application head `5ed9317ce0a8b82dd20a65cf2ecff777718ca963`. Both G06 safety golden tests fail at the ordinary audit INSERT with `UNIQUE constraint failed: audit_log.id`. The already consumed log must never be fetched again. Native clock values were not retained.

ADR required: no. The existing schema already requires unique opaque TEXT event IDs. Correct that implementation without changing schema, audit data/ownership, timestamps, retention, error propagation, filtering, public APIs or golden admission. ADR-059/084 continue to govern canonical task records. A full UUID4 hex value is proposed only after proving there is no public length constraint; do not truncate or coalesce event identities.

## Stage 1: Reproduce with real private SQLite
**Goal**: Add only a disjoint regression module while production and existing tests remain frozen.
**Success Criteria**: Original source collides under fixed/coarse module-local wall-clock observations and synchronized concurrent writers across two auditor instances. Preserve complete event data and a passing forced-duplicate failure control. No process-wide clock patch or sleeps.
**Tests**: New audit-identity module, normal private/offline fixtures, genuine natural RED exit.
**Status**: Complete

## Stage 2: Correct opaque identity generation after release
**Goal**: Generate full clock-independent UUID4 hex IDs after coordinator publication/release.
**Success Criteria**: Final consumer/schema/doc search finds no incompatible length constraint. Keep the ordinary INSERT, uniqueness constraint, timestamps, all event fields, rotation/retention, security filters and original golden assertions unchanged. No collision retry, ignore/replace/upsert or dropped-event workaround.
**Tests**: Fixed/coarse/concurrent regression GREEN and forced duplicate still raises, preserving the original row.
**Status**: Complete

## Stage 3: Verify connected security and golden contracts
**Goal**: Run the whole new module and complete affected golden/security-filter modules under original budgets and controlled external seams.
**Success Criteria**: No model/provider/listener/service/PG/install/network start; original security/golden assertions and event ownership remain intact. Scoped baseline/current syntax, Ruff, format and Bandit separate inherited findings from the new change.
**Tests**: Full affected modules and meaningful data/error/ownership negatives, without golden regeneration or broader pass claims.
**Status**: Complete

## Stage 4: Independent review and normal publication
**Goal**: Freeze exact reviewed source and canonical evidence for coordinator publication.
**Success Criteria**: Independent actual-source review CLEAR and normal publication separately verified. Native Windows, hosted current-head, provider/model and broader CI acceptance stay explicit. Retain the plan while a publication-dependent gate remains open.
**Tests**: Source/SQL/assertion integrity, canonical task checks and final manifest.
**Status**: In Progress

Independent actual-source review is CLEAR at production `04d1e13b26e1a18564a0e7fbb20bc0f2172ec7158f3abd106d891f18ed8aef23` and regression `07f01fec0a49c255bcd495c555e8c6d5315f8618c3d0f5a1773d2b85244d640c`. Local verification and handoff are complete. Actual normal publication remains pending coordinator verification, so this stage and canonical AC3/DoD1 remain open. Native Windows, PostgreSQL and broader qualification are not inferred from review.
