# Persona runtime capacity clock ties — TASK-13260.278.18.83.117

Source baseline: `b6cc47106dd2c95e0367bf2c80a04cc9f9c993b7`; affected production source is unchanged from frozen qualification head `5ed9317ce0a8b82dd20a65cf2ecff777718ca963`.

ADR required: no. [ADR-091](../ADR/091-bounded-durable-persona-session-transcripts.md) already governs bounded, owned Persona transcripts. Resolve equal activity timestamps using newest insertion, as the existing pending-plan cap does; retain the same cap, genuine recency ordering, ownership and stale-publication refusal.

## Stage 1: Reproduce the tied-clock eviction
**Goal**: Associate the canonical child task and add a disjoint deterministic regression module before touching production.
**Success Criteria**: Original production raises the same `create()` lookup `KeyError` with a frozen clock; recency and other-owner controls remain valid. The native trace's missing timestamp evidence stays explicit.
**Tests**: New clock-tie module under normal private/offline fixtures; no services or database provisioning.
**Status**: Complete

## Stage 2: Correct the cap tie-break after coordinator release
**Goal**: Preserve the newest insertion only when session activity timestamps tie.
**Success Criteria**: No evicted-object return workaround, sleep, cap increase, new authority, persistence or existing-test assertion change. Production remains frozen until the coordinator explicitly releases it.
**Tests**: Regression module RED to GREEN; actual recency, per-user isolation, retirement and resume-owner controls.
**Status**: Complete

## Stage 3: Verify connected lifecycle and security contracts
**Goal**: Run the affected manager and transcript modules with existing budgets, official fixtures and private paths.
**Success Criteria**: Natural process exits and complete results retained; original held-await/late-publication assertions remain unchanged. Baseline/current Ruff and Bandit distinguish inherited assertions from new findings.
**Tests**: New regression module, whole Persona session manager module and whole Persona transcript backend module; unavailable real PostgreSQL remains unverified.
**Status**: Complete

## Stage 4: Independent review and bounded handoff
**Goal**: Freeze the exact reviewed source and canonical evidence for normal coordinator publication.
**Success Criteria**: Independent actual-source review is CLEAR; record original RED and final local proof without a native Windows, real PostgreSQL or whole-CI pass claim. Publication is not complete until separately verified by the coordinator.
**Tests**: Source/hash/assertion integrity review and canonical task checks. Remove only this plan when its local stages are complete.
**Status**: In Progress

Independent actual-source review is CLEAR at production `fd7b1144798448032d19bad16e7160c574e22d23d8b1d5a8c4f5def7b8370f99` and regression `a00661d919303352a7cb9de0f95dae164f6d8bdc87d0d36e16fa2d0954825465`. Local verification and handoff are complete. Normal publication remains pending coordinator verification, so this stage and the canonical task stay open; no native Windows or real PostgreSQL acceptance is implied.
