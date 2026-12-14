---
id: TASK-16399
title: Port reverse-image search to current dev
status: Done
references:
- Docs/ADR/310-reverse-image-search-authority-and-storage.md
- Docs/Design/2026-09-05-reverse-image-search-tools-design.md
- Docs/Development/REVERSE_IMAGE_SEARCH.md
- https://github.com/rmusser01/tldw_server/pull/4579
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Port the approved reverse-image search design and tested feature from codex/reverse-image-search (587d428bd7) to the dev-based branch at 2c529961e2. Preserve three MCP tools, matching REST operations, provider and custom backend support, and privacy, egress, approval, admission and persistence boundaries.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Apply the feature delta without stale history, historical task ID collisions, or unrelated baseline changes.
- [x] #2 Preserve dev AuthNZ migration and storage behavior while supporting image originals and staging on both backends.
- [x] #3 Integrate the three tools, REST, providers and startup with current interfaces and the approved security contract.
- [x] #4 Record feature and cross-cutting tests, static and Bandit results, independent review and remaining verification limits.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: yes. The port brings a new public tool family and durable upload and staging rules into dev. Record the previously approved design as a proposed integration ADR governed by ADR-026 and ADR-033, with ADR-090 as the configured-origin precedent. Target base 2c529961e261982a933bd26e5b605f25543d3e48. Original implementation base 6ea2ee76ea8051094e11f9e03f05cd073e07d894. Source 587d428bd7aa6d2ddc4c01e47fb598989607e8ec.
Separate local branch codex/reverse-image-search-dev-20261211 based on fetched dev 2c529961e2. Three-way feature patch excludes historical tracking, four already-fixed AuthNZ fixture registrations, and obsolete external-content SQLite FTS work. Contract RED is absence of Image_Search on dev. Contract and outbound inventory GREEN: 63 passed using Python 3.12.13, FastAPI 0.165.2, Pydantic 2.13.5, and Starlette 1.10.0 in an isolated dependency overlay. Initial dev unit smoke: 305 passed before three packaging fixture errors from missing wheel in the existing venv. Added wheel only in the isolated overlay. Proposed ADR-310 documents the port boundaries and ADR-026/033/090; ADR-148 outbound inventory adds declarations without granting authority.
Feature gate: 658 passed and 1 optional OpenTelemetry contrib skip with local Redis and PostgreSQL. The mounted upload flow passed all 12 scenarios. PostgreSQL approval and Media FTS: 13 passed. Exact scoped approval was reproduced as a PostgreSQL parameter-type failure in two real fixture cases before the casts. Tests then verified missing approvals, exact match, mismatch, and one-time use with and without a conversation ID. Existing approval and image privacy tests: 33 passed. Media original persistence: 42 passed after updating the cleanup test to use the current ingestion injection point.
OpenAPI fingerprint and frontend path union reproduce from the updated application. An archived clean dev export shows seven paths of existing snapshot drift. Against live clean dev, the port adds exactly five paths and ten schemas, without modifying or removing an existing path. The release wheel contains both image packages and the search entry points. Ruff had 46 baseline diagnostics and zero new diagnostics. Compilation, new-scope formatting, repository guards, and whitespace checks succeeded. Bandit found only the pre-existing B105 false positive for password-reset table DDL in AuthNZ migrations, and no results in the approval delta. Test-only findings were reviewed as synthetic fixtures and test infrastructure.
Two router contract failures reproduced at the clean dev base: a duplicated sync route key causes a stale prefix assertion, and a fake skills module lacks get_skills_service when the optional agent-lessons router loads. A broad port unit run hit one moderation incident timing failure. The moderation file passed all 69 tests in independent reruns on both the base and port. The unit lane is being rerun separately.
Independent read-only review of the frozen port found no blockers after fixes. Follow-up confirmed host persona and group scope, whole-call versus per-hop rule evaluation, dormant configuration and startup registration, mounted REST DI, PostgreSQL FTS owner reconciliation and staging DML grants, and streamed upload limits. Final narrow review matched SHA-256 9071f73936f4ba2331b8d5ca38553046b914a63140275cabd8bfa557b4922a16 and signed off on PostgreSQL casts and the upload test repair. The subsequent real PostgreSQL approval and FTS run passed.
Limits: live paid Lens, Bing, and TinEye and real multi-instance staging-blob storage were not exercised. OpenTelemetry contrib instrumentation was unavailable. An interrupted writer can leave a pending media row that blocks identical uploads until the row is retired by an operator after confirming the writer stopped. That behavior was inherited and remains documented.
Final unit smoke on the port passed all 760 tests with 422 deselected, matching the clean dev baseline. The initial moderation timing failure did not recur. The previously skipped contrib tracing test separately passed with OpenTelemetry instrumentation 0.66b1 in a temporary overlay. Its test explicitly enables its local in-memory SDK to override the repository test default. No application dependency or global telemetry setting changed.
Draft follow-up: merged dev 6e2303f2e4 into the branch at 11c129dc81 with no conflicts. The full feature rerun with contrib installed reproduced a native telemetry test failure. FastAPI intentionally suppresses its native logger when it detects the contrib middleware in the active ASGI stack. The native test was invoking the helper that installs contrib, even though its assertions require native logs and request processors.
The native telemetry tests now use the native exclusion helper directly. The separate contrib test still exercises actual contrib middleware. The runtime suite passed all 27 selected tests with both implementations installed and no production changes. Black, Ruff and scoped Bandit were clean. The merged branch passed 117 smoke tests and its pre-commit hooks. The only jobless push workflow failure also appears on the dev base with identical CI YAML.
Renumbered from TASK-16182 on draft PR #4579 because the separate legacy CI repair, draft PR #4572, already uses that ID. Backlog.py checked origin/dev and open pull requests before the renumber.
Moved from TASK-16188 to TASK-16399 during #4579 review because #4728 also carries TASK-16188. Previous TASK-16182 belongs to #4572.
Rebased #4579 onto 557219f316. Resolved startup rollback, strict all-key Redis reservations and the API fingerprint. Moved the proposed decision to ADR-310 and the task to TASK-16399 to avoid parallel PR collisions. All 23 focused regressions passed. The final image and Redis run passed 724 with one optional instrumentation skip and two existing expected failures. Integration rerun passed 498 with three failures also reproduced on untouched dev (one router prefix and two Jobs completions awaiting #5046). The non-owner PostgreSQL migration passed. No new Ruff or Bandit issues beyond test assertions. Size violations fell from 24 to 22 including duplicate handler reports, all remaining on dev too. The OpenAPI snapshot and route union match. Remains draft for live provider and multi-instance storage qualification.
Rebased #4579 onto 121f3a9aaf. Reproduced the deferred image startup NameError after the Chroma cleanup and restored the contextlib suppress import. Verified the runtime and startup order with 680 passing tests including native PostgreSQL and Redis. One optional FastAPI instrumentation test skipped because the package is absent. The regenerated OpenAPI fingerprint and paths passed independent comparison. No new Ruff diagnostics or Bandit findings beyond test assertions. ADR-069 still applies and ADR-310 remains proposed. Keep in draft for live providers and multi-instance storage qualification.
Rebased #4579 on dev 49b6f1ecbe. Preserved cleanup of staging files and kept ADR-309 alongside proposed ADR-310. Ran image search, MCP, startup, media, permissions, storage and related tests using local Redis and PostgreSQL. Initial results were 1,239 passes, one optional instrumentation skip and one failure also reproduced on clean dev. The router contract keyed two distinct sync mounts by their shared feature gate. Asserted both mounts independently and added the image-search mount check. All 181 router contract tests passed on rerun. API fingerprint, paths and Python compilation passed. No new Ruff or non-assert Bandit findings. Draft pending live provider and multi-instance storage qualification. Check retained-original accounting with #5026 before landing both.
Rebase onto 7f89aaaba5 after #4571 and #4574. Keep the MCP Hub implementation from dev. Its nullable filters are already typed and its insert operations return the exact row rather than finding a possibly concurrent row by name. The only API fingerprint difference is the merged Kanban bulk-label description. Substituting its prior text in memory reproduced f01572dc61bd exactly. All 2395 paths still match. No change to the proposed architecture decision.
Combined with #5026 at 5e96a65873, the mounted route stored a PNG and returned HTTP 200 even though the quota service would have refused it. Exercise the denial through the mounted endpoint and require 413, no stored object and no active Media row. Keep the draft held for joint quota qualification.
All 236 MCP Hub, approval, router and tool checks passed. An additional 684 image and gateway cases passed with Redis and PostgreSQL. Optional FastAPI instrumentation absent, one skip. All 42 image upload tests passed with the mounted quota regression. The combined #5026 run passed 103 checks after restoring its quota preflight. The published image writer still needs joint serialized quota accounting verification, live provider tests and multi-instance qualification. All 95 Python files compiled, no new Ruff or Bandit findings other than four test assertions. Regenerated fingerprint and path union passed. Remains draft.
Rebased #4579 on 69162789d7. Verified the tree independently except for the generated fingerprint, then matched two independent exports of 2397 paths and 3627 schemas and regenerated TypeScript per ADR-069. Five added routes and ten new schemas, no changes to existing operations. Router, MCP and image tests had 840 passes, three skips. All 80 admission and runtime checks including those skips passed with isolated Redis and OpenTelemetry. No new production Ruff or Bandit diagnostics. Hold for provider and multi-instance storage qualification.
Full-suite coverage guard with #5114 reported 18 uncovered image modules. Assigned Image_Search to a separate Linux shard on Python 3.12 and 3.13 so the suite runs without taking time from image generation. There are now zero new uncovered files and all 16 selected workflow checks passed including the matrix limit. Existing ADR-096 applies.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Implementation commit 4407d49b8b ports the three opt-in Unified MCP tools and matching REST operations, Google Lens and Bing Visual Search via SerpApi, TinEye, and the configurable self-hosted HTTP contract. The branch starts at dev 2c529961e2. Verification passed 658 feature tests plus the optional contrib test separately, all 760 backend unit smoke tests, 13 PostgreSQL approval and FTS checks, and 42 media persistence checks. Independent review found no blockers after fixes. The OpenAPI snapshot and wheel were verified. Bandit identified no new production finding. Two unrelated router contract failures also reproduce on dev. Live commercial behavior, physical multi-instance staging storage, and automatic recovery of inherited interrupted-original records remain outside the verified scope. The completed execution plan is recorded in the implementation commit.
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [x] #1 Acceptance criteria completed
- [x] #2 Tests or verification recorded
- [x] #3 Documentation updated when relevant
- [x] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [x] #5 Final summary added
- [x] #6 Known skips or blockers documented
<!-- DOD:END -->
