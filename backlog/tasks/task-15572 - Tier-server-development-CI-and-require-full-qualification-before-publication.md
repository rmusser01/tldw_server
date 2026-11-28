---
id: TASK-15572
title: Tier server development CI and require full qualification before publication
status: In Progress
labels:
- ci
- release
references:
- https://github.com/rmusser01/tldw_server/pull/3508
- https://github.com/rmusser01/tldw_server/pull/3540
- Docs/ADR/096-tiered-development-and-release-ci.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Use focused CI for every dev PR and require full cross-platform CI before merging into main or publishing server artifacts. Retain nightly broad Linux regression on dev.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Nightly runs the broad Linux regression suite at the dispatched dev SHA, deduplicates successful or active runs for that SHA and retries failed attempts.
- [ ] #2 Main promotion and server package and image publication depend on full cross-platform and package checks on their own event SHA, with missing and skipped results rejected.
- [x] #3 Targeted routing and publication contracts pass, and rollout, live qualification, protection and rollback steps are documented.
- [x] #4 Backend changes on dev PRs use the bounded smoke job by default for same-repository and fork PRs. No broad regression matrix runs on dev PRs. Existing path-scoped required gates and license admission remain enforced.
- [x] #5 Main protection requires the observed Main PR release qualification GitHub Actions check at the current base, alongside the existing license check.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: yes. ADR path: Docs/ADR/096-tiered-development-and-release-ci.md. The workflow changes the durable PR, nightly, and release gating policy and preserves ADR-063 merge queue and existing license admission. Implementation order: record ADR and rollout, prove routing and verdict contracts, reuse the existing matrices and package checks for release callers, then verify focused tests and workflow lint. Keep opt-in off until scheduled and release qualification are proven.
Local implementation on codex/server-tiered-ci. All 350 focused workflow and Backlog contracts, 25 backend smoke tests and six mocked dispatcher cases passed. Actionlint and targeted Ruff passed. Bandit reported no issues in new Python files. The wheel and sdist passed make pypi-check, and the wheel imported in a clean local install without runtime dependencies. All six baseline full matrix definitions, runner types, timeouts and test steps remain intact, with main PR jobs selecting the merge SHA. Pending GitHub qualification includes a normal associated PR, the scheduled nightly at its dev SHA, a non-publishing release validation with dependency installation, and verification of strict branch protection before enabling light CI.
Maintainer correction: the target branch sets the policy for all PRs. ADR required: yes. ADR path: Docs/ADR/096-tiered-development-and-release-ci.md. Revise the existing proposed ADR to keep dev fast by default and require full CI on main, preserving ADR-063 and the existing dev gates.
The dev queue keeps its seven protected workflows and the trusted license check, including the backend-required unit and startup smoke on rebased heads. Supplemental CI uses smoke or a backend no-op on normal dev PRs. Nightly and release select the full Linux matrix; main PRs also select the macOS/Windows matrices and package check. The Linux qualification job provisions PortAudio before installing the wheel and runtime dependencies.
Branch-policy correction verified locally: 691 dev and 683 main workflow contracts passed, with one runner-only test skipped in each. All 25 backend smoke tests passed. Actionlint, Ruff and shard coverage passed on both candidates, and Bandit found no new findings in the touched Python tests. Hosted merge and branch protection verification are pending.
Hosted main qualification found two test prerequisites. The macOS Python 3.13 tooling shard now reuses the Python 3.12 Compose setup. The Windows upgrade contract now locates Bash and launches its isolated Python fixtures through the shell. The original hosted failures were job 136523705785 and job 136523706411. Local targeted suites passed 221 and 131 tests. Ruff, Actionlint, and Bandit passed. Hosted requalification is pending.
Main full CI run 44780567191 exposed 15 portability failures in Windows core-utils-tooling. Keep the full release shards and real transport assertions. Use POSIX file-mode contracts where supported, keep reuse orchestration and fail-closed guard coverage, match HTTP fixture deadlines to Windows timer resolution, and retire the test listener before checking pending tasks. Reused the deadline-test margin changes from dev commit 3dc2d0d9a4. Focused macOS verification: 214 tests passed with loopback enabled, then 4 deadline cases passed again with the tighter DNS elapsed bound. Ruff and Actionlint passed; Bandit reported no new findings beyond standard pytest assertions. Hosted rerun pending.
Hosted full release run 44815798828 passed all five previously failing macOS and Windows shards. Two later Windows admin suites exposed a missing SYSTEMROOT in the isolated storage test child (CPython #118234) and the webhook fixture's socket guard running before Windows creates its event-loop socket pair. Pass SYSTEMROOT through the existing allowlist and install the guard from an async fixture. Both storage profiles and external-network detection stay covered. The local storage suite passed 68 tests. A loopback socket-pair reproduction failed before the webhook change and the repaired admin watchlist/webhook suite passed 47 tests. Ruff passed and Bandit found no new issues.
Full main run 44863278197 passed packaging and the repaired Windows 3.12 admin shards. The Windows auth-integration fixture exceeded the 32,767-unit CreateProcessW command-line limit, and the auth unit suite assumed environment names retain their case on Windows. The shared child runner reads UTF-8 source through stdin, and the casing assertion uses the detector's supplied mapping while still checking production detection in the real environment. The command-limit reproduction failed beforehand. After the fixes, 147 focused tests passed with 65 fixture skips. Ruff and Bandit found no new issues. A wider local run reproduced a baseline MIME-detection failure with libmagic unavailable; the current hosted Ubuntu storage shards passed for Python 3.12 and 3.13.
Windows 3.12 release jobs 136767389711 and 136767389714 exposed SQLite fixture portability and a persona session admission bug. Exercise URI escaping with portable special characters and reopen the deleted database after releasing the pooled handle. Make room under the existing per-user cap before publishing a new persona session so equal wall-clock timestamps cannot evict it. ADR-091 already governs runtime bounds, and this correction needs no new ADR. The fixed-clock regression reproduced the original KeyError, then passed. The targeted database and session suites passed 92 tests with 16 fixture skips. Bandit and Ruff found no new issues. Hosted requalification is pending.
Windows 3.12 release job 136767389717 found native asset tests assuming working descriptor-relative byte I/O on hosts that deliberately refuse it. ADR-050 and the H2 design preserve that storage contract (TASK-13583). Gate only supporting-platform byte cases, leave portable database, schema and preflight checks active, and verify that missing primitives cannot write, publish, remove bytes or release quota. No storage implementation or CI gate change is needed. Read the native fork JSON fixture explicitly as UTF-8. Local CPython 3.12 with hosted puremagic 2.3.0: 274 native tests passed with 265 fixture skips; missing-primitive and CP1252 simulation: 84 passed with 455 skips. Another 177 AuthNZ, SQLite and Persona tests passed with 18 fixture skips. Ruff passed on the native suite. Bandit found no new issues. Hosted requalification is pending.
Windows 3.12 job 136861546701 on release run 44905942208 detected a retry after the delay exhausted the absolute deadline. A frozen monotonic clock reproduced the issue for status, network, and redirect retries. Retain the capped sleep and raise TimeoutError when the requested delay uses or exceeds the budget, even if the clock still reports the previous tick. The existing ADR-051 retry schedule and egress policy still govern. The soak fixture also allowed duplicate adjacent wall timestamps, a reproduced cause of healthy evidence rejection. Reuse the existing deterministic timestamp fixture and include evidence failures in the assertion. Python 3.12: 75 focused HTTP and 40 soak tests passed. Ruff and Bandit found no new issues, and hosted verification is pending.
The complete HTTP client suite passed 452 tests on Python 3.12. Independent review found no blocking issues and recommended an exact-fit Retry-After regression. The test now distinguishes that header from jitter and all 22 deadline cases passed again.
Hosted run 44905942208 passed all five Windows 3.12 shards that had reported AuthNZ and database failures in the previous run: auth-integration-s-z (136861549658), auth-core-unit-m-z (136861551627), and db-management-m/n/o-r (136861553399, 136861553362, 136861553482). The exact-head packaging build and clean wheel import passed (136862333652). The tooling timing corrections require a new exact-head full qualification.
Hosted macOS tooling job 136912993847 reproduced the function-size ratchet: the retry correction took _fetch_httpx_response to 375 lines against its existing 373-line ceiling. Use an unlimited remaining budget when no deadline exists and keep the same bounded wait and timeout decision. All 321 lint ratchet tests and 492 HTTP and soak tests passed on Python 3.12. Ruff passed, Bandit found no new issues, and the function-size ceiling remains in force.
Main qualification run 44929518852 passed 1,182 jobs, including the earlier Windows AuthNZ and database repairs, all tooling shards, packaging and clean wheel import. The remaining 31 failed shards and six canceled shards blocked the main gate. Each canceled Windows Python 3.13 shard reached the 35-minute job budget. Its matching Windows Python 3.12 job needed 43 to 57 minutes to finish or report its assertions. Give Windows Python 3.13 the same 60-minute budget as Windows Python 3.12 and preserve all shards and the existing strict gate.
Repair PostgreSQL fixture loop ownership and child pool shutdown, close SQLite handles before Windows cleanup, preserve the LF-specific chatbook fixture, isolate the reading-digest database, and use portable paths and subprocesses. Make the Claims SQLite URI compatible with Chroma on Windows and close the Jobs SQLite connection after migrations. Preserve filesystem path validation during overlapping cleanup, and share a 64-frame and 1 ms WebSocket burst budget so timers run even with a coarse clock. Keep real route, persistence, cancellation and transport assertions and stub external model output in fixture tests. No new ADR is required. The current ADR-096 release policy and existing Claims and Jobs contracts remain authoritative.
Local Python 3.12 verification included 23 native database and bootstrap tests using the repository PostgreSQL fixture, 55 Chat, Chatbooks, Prompt Studio and Collections tests, 120 Claims vector and collision cases, 238 Claims property and handler cases, 65 Jobs cases, 651 platform cases, 106 integrated media and Workflow cases, and 79 final storage and Workflow cases. The earlier full CI and lint ratchets passed 1,450 cases with six skips. Actionlint and scoped Ruff passed with zero new diagnostics. Scoped Bandit found no new application findings. Its 13 extra reports are pytest assertions. Hosted requalification is pending. PR #3508 merged first, with light CI verified on dev and the exact-head main qualification requirement verified live for #3540.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [ ] #1 Acceptance criteria completed
- [x] #2 Tests or verification recorded
- [x] #3 Documentation updated when relevant
- [x] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [x] #6 Known skips or blockers documented
<!-- DOD:END -->
