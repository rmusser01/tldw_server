# ADR-134 — Admit bounded, identifiable persona dialogue-tree runs

**Status:** Proposed

**Date:** 2026-12-03

**Decision owner:** Evaluations and Persona maintainers

**Related tasks:** TASK-15721.2486, TASK-15721.2487, TASK-15721.2488

## Decision

The persona robustness recipe accepts runs whose target/scenario product fits an operator-configured work budget and whose target and scenario IDs identify one result each. Version 2 treats an expected candidate ID as a supervised label and compares it with the actual selection after deterministic sorting and pruning.

## Context

One request can expand persona and character lists into many targets. Each target builds a tree for every scenario and scores its candidates. Persisted runs may have been admitted by an older worker. Reports are used both for manual review and to inspect individual trajectories.

## Alternatives considered

- Independent limits per list admit a large Cartesian product and cannot account for differences in candidate counts between scenarios.
- Treating free-form expectations as supervised would require a semantic judge. The offline engine observes candidate selection directly.
- Using a positional tree node ID as a source candidate ID would misidentify candidates when the engine sorts them.

## Consequences

Each target pays one unit per scenario plus one per candidate. Admission uses collection lengths before materializing target combinations or walking candidate lists. The default limit is 4,096 units. Operators can set a positive integer in `EVALUATIONS_PERSONA_DIALOGUE_MAX_WORK`. Workers recheck historical pending work under their current budget.

Target IDs and case IDs must each be unique after normalization. Trace keys retain the existing target prefix and encode percent and colon in the case component. Already completed runs keep their saved reports. The recipe version participates in reuse hashes so new launches request version 2 semantics.

Labeled scenarios provide a string `expected_candidate_id` and unique non-empty string `candidate_id` (or `id`) on every candidate. Per-target case outcomes record expectation, selected ID, and match. A fully pruned case misses its label. Free-form `expected`, `expected_behavior`, and `reference` annotations alone follow the existing unlabeled review workflow. A dataset mixing labeled and unlabeled cases fails validation.
