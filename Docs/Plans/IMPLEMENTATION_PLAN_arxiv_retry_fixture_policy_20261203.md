# arXiv retry fixture policy — TASK-13260.278.18.83.129

Baseline Native head: `fe2854d10835870574e1f39a298365d232ac55a1`. Original Windows 3.12 failure: `47175053907` / job `144555948923` at frozen `5ed9317ce0a8b82dd20a65cf2ecff777718ca963`. The already consumed log must never be fetched again.

ADR required: no. [ADR-026](../ADR/026-security-outbound-egress-and-ssrf-policy.md) keeps central egress authoritative. Scope only the retry test's declared inputs: strict profile, single provider allowlist entry, port443 and private-address blocking. Production, CI, shared fixtures, original assertions and budgets stay unchanged. ADR-059/084 govern the canonical task.

## Stage 1: Reproduce the original policy conflict
**Goal**: Run the unchanged original retry test under the exact CI allowlist before any source edit.
**Success Criteria**: Genuine host-allowlist rejection with a natural exit; DNS and I/O fakes prevent network access. Bind the source fixture/policy ownership rather than blaming cached state or changing production.
**Tests**: Original full retry-test node; normal private/offline/no-Docker profile.
**Status**: Complete

## Stage 2: Declare the local test policy
**Goal**: Give only the retry test a temporary strict provider policy.
**Success Criteria**: Keep original503→200/two-slot assertions and all original function bodies after inverting only the explicit policy-setup call. No production/CI/global fixture change or bypass of canonical evaluation.
**Tests**: Original retry GREEN; foreign-host/private-DNS/port refusal before I/O and slot entry; exact restoration after both success and exceptions.
**Status**: Complete

## Stage 3: Verify complete connected scope
**Goal**: Exercise complete affected arXiv/provider/orchestration modules and scoped central policy contracts.
**Success Criteria**: Private fixtures, no local servers/browsers/models/installs/network; original budgets/security verdicts preserved. Baseline/current syntax, Ruff, Black and Bandit disclose inherited diagnostics with zero new non-assertion findings.
**Tests**: Whole arXiv ingestion/sanitizer/provider adapter and HTTP orchestration modules plus central egress controls, chosen after source inspection.
**Status**: Complete

## Stage 4: Independent review and normal publication
**Goal**: Freeze reviewed source and canonical evidence for coordinator publication.
**Success Criteria**: Independent actual-source review CLEAR; publication separately verified. Fresh native Windows, hosted current-head, models/providers, PostgreSQL and full-CI acceptance remain explicit. Retain this plan while publication-dependent work is open.
**Tests**: Source/assertion integrity, canonical task checks and exact manifest.
**Status**: In Progress

Independent actual-source/preservation review is CLEAR at test `f4c2289dbb252f8fc20ce4a1006dc3bff7cecad38c550f1604fcf616b5d8724f`. Local verification and handoff are complete. Normal publication remains pending coordinator verification, so stage4 and canonical AC4/DoD1 stay open. Fresh native Windows, the full research-websearch owner and broader qualification are not inferred from this review.
