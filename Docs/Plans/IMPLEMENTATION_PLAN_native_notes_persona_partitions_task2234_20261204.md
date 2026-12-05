# Native Notes/Persona workload partitions — Task2234, 2026-12-04

Task: TASK-2234; parent TASK-13260.278.18.83; Native PR4264.

Windows3.12 job145413553690 in exactfcab full run47438334852 has explicit overall-time-limit/cancellation annotations. The log has no failed-case or finish summary; the slow or stuck case remains unknown. The native matrix combines Notes, Notes_NEW, Persona and Personalization, while both Linux matrices already give those exact four domains separate budgets. Extend those existing whole-domain partitions to the remaining Mac/Windows native matrices. Keep original workloads, services, commands, runner admission, maxparallel and all job/case limits. A successful partition ownership proof does not establish hosted runtime fit or fix a specific slow case.

ADR assessment: no new durable rule; this follows existing Task2234 workload partitioning. ADR059/084 govern tracking, accepted rationale unchanged.

## Stage 1: Reproduce the missing native partition contract
**Goal**: prove the existing four-domain ownership oracle rejects the old native rows.
**Success Criteria**: old workflow RED on the extended oracle; freeze complete workflow/contracts and exact owned file inventory before implementation.
**Tests**: pure YAML/path ownership only; no application, SDK, PostgreSQL or native startup.
**Status**: Complete

The extended actual ownership oracle failed on the old combined macOS3.12 row. Three literal definitions change: macOS3.12, Windows3.12, and shared3.13 (also used by its Windows alias). Both Linux definitions already have these four domains. The resulting six cohorts are223/221/199/199/199/199=1240, with maximum223 unchanged.

## Stage 2: Extend the existing domain partition
**Goal**: split only the three native matrix definitions into the same four owners.
**Success Criteria**: every original file belongs to exactly one owner across all six OS/Python cohorts; complete byte/parsed-YAML inverse recovers the old workflow; all other steps/settings/limits stay exact. Native cells1228->1240, maximum matrix223 unchanged.
**Tests**: ownership oracle, full configured workflow contracts, omission/duplication rejection, syntax/Ruff/scoped Bandit, cached actionlint and independent actual review. Raw inherited findings remain separate from changed-scope findings.
**Status**: In Progress

Complete workflow byte/parsed-YAML inverse is exact; every unrelated step, service, admission and budget remains unchanged. The ownership oracle rejects omitted owners, duplicate owners, narrowed paths and extra metadata. The complete contract run exposed two previously unregistered TEMP browser jobs; adding them to the existing browser inventory also subjects them to the existing supported-Ubuntu-image test, without excluding workflows or weakening that test. Final combined workflow/credential controls pass91cases plus2credential subtests in13.47s; the two subtests overlap their one credential-test method and are not additional native cases. All463original contract assertions and79other top-level functions remain unchanged. Source Ruff0; Bandit445LOW remains baseline=current/errors0; cached actionlint passes. Independent review and hosted fit remain pending.

## Stage 3: Publish and observe actual owners
**Goal**: normal reviewed same-PR publication and whole-owner hosted evidence.
**Success Criteria**: independent final-index review, normal cached checks, exact-head actual test execution; all four complete owner results must qualify. No skipped/partial/old-head substitution.
**Tests**: full repaired native source when ready; no unchanged CI retries or arbitrary budget increases. Historical slow-case cause and hosted fit remain open until observed.
**Status**: Not Started
