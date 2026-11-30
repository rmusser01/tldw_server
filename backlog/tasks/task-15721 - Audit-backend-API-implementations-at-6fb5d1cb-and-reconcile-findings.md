---
id: TASK-15721
title: Audit backend API implementations at 6fb5d1cb and reconcile findings
status: Done
created_date: 2026-11-27 21:46
labels:
- backend-audit
- coverage
priority: high
documentation:
- backlog/docs/backend-api-audit-6fb5d1cb-manifest.md
- backlog/docs/backend-api-audit-6fb5d1cb-coverage.md
- backlog/docs/backend-api-audit-6fb5d1cb-shared-behavior.md
updated_date: 2026-11-29 18:57
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Track the requested module-by-module audit of committed backend production sources at 6fb5d1cbf21f46f78d6bb77609f7bef3f47091b2. This checkout also contains unrelated pending changes. Line references and evidence use the Git object. Keep the exact inventory, examined files, task IDs, exclusions, open leads and resume location in Backlog.md.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A reproducible, feature-grouped manifest covers routes, dependencies, schemas, core and DB implementations, migrations, services, workers and first-party entry-point dependencies.
- [x] #2 Each implementation review batch records its exact paths, callers and tests, findings, limitations and next file.
- [x] #3 Shared behavior and actual workload costs are checked across modules, with intentional differences recorded.
- [x] #4 Every verified actionable issue maps to a specific new or existing task and final per-module counts reconcile to the manifest.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Pin the source and inventory tracked implementation files.
2. Trace features in batches and record an explicit coverage ledger.
3. Compare repeated behavior with shared helpers and verify cost/compatibility.
4. Reconcile the ledger, task IDs, priority and outstanding work.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Baseline search found design-only [audit record 12023](https://github.com/rmusser01/tldw_server/blob/6fb5d1cbf21f46f78d6bb77609f7bef3f47091b2/backlog/tasks/task-12023%20-%20Design-comprehensive-repository-audit-with-parallel-agents.md) and planning-only [audit record 12024](https://github.com/rmusser01/tldw_server/blob/6fb5d1cbf21f46f78d6bb77609f7bef3f47091b2/backlog/tasks/task-12024%20-%20Create-comprehensive-repository-audit-implementation-plan.md). Their scopes concern a different, repository-wide process. This task tracks execution of the backend API audit.
Baseline batch. DOC-1 (backlog/docs/backend-api-audit-6fb5d1cb-manifest.md) enumerates 2,839 tracked sources across 14 feature groups, with a pinned repository path per ID and a reproducible SHA-256 digest. Evidence comes from an isolated git archive of the commit. Counts exclude tests, model data, third-party/browser assets, and build-only examples. Static searches cover route groups, API utilities, core Utils, dependencies and database abstractions. Only paths recorded in the coverage ledger earn implementation-review credit. Detailed open batches and finding IDs follow. Next global path in manifest order: Dockerfiles/ACP/Dockerfile.
First implementation checkpoint is recorded in the coverage ledger. It contains per-feature counts, exact manifest-ID ranges for the Jobs/storage, media/retrieval, content and registry/utility batches, and the first open path. The initial 427 unique paths include 89 declaration-only files. Additional caller fragments and 2,694 compiled Python sources serve as evidence without receiving automatic full-file credit. Initial links include TASK-15721.1001, .1006, .2001 and .3001. The feature ledger is the source of truth for later checkpoints.
Checkpoint 2. DOC-2 records 760 unique reviewed manifest entries, including 89 bodyless declaration modules and 113 verified import-only facades. The next unreviewed file in repository order in this checkpoint is ID 1, Dockerfiles/ACP/Dockerfile. The ledger lists exact per-feature ranges and confirmed IDs. DOC-3 inventories 727 directly imported helpers or interface types across API utilities/dependencies, core Utils and DB abstractions, with matched callers and contract differences. Static checks identified 2,700 HTTP/WebSocket decorator declarations and 609 cross-file duplicate-body groups for follow-up. Using the pinned FastAPI 0.136.3, 239 router-contract and API-utility tests passed. An initial run with locally installed 0.142.2 failed 12 tests on opaque included routes. It was excluded as a baseline defect. Three real literal-route dispatch failures were confirmed with 0.136.3, and MCP runtime-vs-registry order was verified correct. Backlog checks include open and completed work plus post-baseline fixes on separate local refs. Only Backlog records are modified.
Final implementation and filing batches are reconciled in DOC-2. DOC-3 distinguishes local measurements from code-derived costs and identifies checks still needed for exploratory leads. The source review covers every manifest ID.

This review examined the backend at the pinned commit. The pull request carries its findings onto a newer dev branch. Recheck a finding against the current implementation before scheduling a fix. The audit moved from local number 12028 to TASK-15721 because dev already assigned the earlier number to an RPG task. Each finding keeps its original child suffix.

The records follow [ADR-059](../../Docs/ADR/059-backlog-py-task-editor-cutover.md) for editing and [ADR-084](../../Docs/ADR/084-backlog-task-ids-unique-checked-on-every-pr.md) for ID uniqueness. This records-only change requires no new architecture decision.
The findings are published in [PR #3730](https://github.com/rmusser01/tldw_server/pull/3730). The requested first groups run independently. Data recovery starts with atomic workflow imports, and tenant isolation starts with authenticated RAG scope. The [remediation groups](../docs/backend-api-audit-6fb5d1cb-remediation-groups.md) record six current-dev rechecks and assign all 2,470 open findings to eight work groups.
Remediation checkpoint, 2026-11-30. The 21 implementation PRs below target `dev`. They cover 31 findings from this audit and two additional defects discovered during verification, TASK-15879 and TASK-15880. Of the 2,470 original findings, 96 are In Progress and 2,374 are To Do. Each implementation PR carries its own backlog-py records and verification evidence.

- Personalization, audiobooks, Gmail, connectors, and compatibility fixes. [personalization export and transactions #3859](https://github.com/rmusser01/tldw_server/pull/3859), [audiobook artifacts and chapter IDs #3860](https://github.com/rmusser01/tldw_server/pull/3860), [Gmail sync durability #3862](https://github.com/rmusser01/tldw_server/pull/3862), [connector JSON #3866](https://github.com/rmusser01/tldw_server/pull/3866), [connector timestamps #3868](https://github.com/rmusser01/tldw_server/pull/3868), [moderation migrations #3867](https://github.com/rmusser01/tldw_server/pull/3867), [voice registry upgrades #3869](https://github.com/rmusser01/tldw_server/pull/3869).

- Data storage, recovery, and daily usage. [migration leases #3861](https://github.com/rmusser01/tldw_server/pull/3861), [Data Tables publication #3863](https://github.com/rmusser01/tldw_server/pull/3863), [SQLite transaction outcomes #3864](https://github.com/rmusser01/tldw_server/pull/3864), [media trash restores #3865](https://github.com/rmusser01/tldw_server/pull/3865), [daily usage ledger #3870](https://github.com/rmusser01/tldw_server/pull/3870).

- Visual novel editing and reads. [draft validation #3871](https://github.com/rmusser01/tldw_server/pull/3871), [generation profile maps and batched reads #3872](https://github.com/rmusser01/tldw_server/pull/3872), [profile initialization and restore #3873](https://github.com/rmusser01/tldw_server/pull/3873), [script listings and revision-consistent graphs #3876](https://github.com/rmusser01/tldw_server/pull/3876).

- Jobs, agent databases, and Notes. [PostgreSQL lease caps #3874](https://github.com/rmusser01/tldw_server/pull/3874), [queue counts after enqueue and reclaim #3875](https://github.com/rmusser01/tldw_server/pull/3875), [concurrent Jobs schema startup #3878](https://github.com/rmusser01/tldw_server/pull/3878), [agent store schema versions #3877](https://github.com/rmusser01/tldw_server/pull/3877), [Notes import keyword membership #3879](https://github.com/rmusser01/tldw_server/pull/3879).

All 21 published heads were combined with `dev` at `8c0c7b72a43f`. The combined suite passed 962 tests with native PostgreSQL enabled and zero skips. Separate end-to-end checks passed for VN authoring (6), Gmail persistence (2), and Jobs and the resource ledger (12). All 210 PR pairs had compatible edits to shared files. The 33 backlog records on this branch match their implementation branches.

The canonical OpenAPI export was byte-identical on `dev` and on the combined implementation across 2,158 paths and 3,349 schemas. Both matched the checked-in TypeScript path list. The checked-in fingerprint already differs from the locally generated one on `dev`. The broader Notes suite passed 505 of 513 tests with PostgreSQL required. The same eight auto-title tests failed on untouched `dev` because their setup references the removed `get_registry` symbol.
Eight regular remediation PRs target dev. [#3880](https://github.com/rmusser01/tldw_server/pull/3880) covers webhook delivery claims and retry timing, [#3881](https://github.com/rmusser01/tldw_server/pull/3881) Scheduler attempt ownership and deadlines, [#3882](https://github.com/rmusser01/tldw_server/pull/3882) workflow artifact deletion, [#3883](https://github.com/rmusser01/tldw_server/pull/3883) legacy Claims storage and recovery, [#3884](https://github.com/rmusser01/tldw_server/pull/3884) prompt bulk import, [#3885](https://github.com/rmusser01/tldw_server/pull/3885) Companion cards, [#3886](https://github.com/rmusser01/tldw_server/pull/3886) Research storage and streaming, and [#3887](https://github.com/rmusser01/tldw_server/pull/3887) prompt export. All 20 original task records match the published PRs. Nineteen await merge and TASK-15721.3392 was verified fixed on dev. The 2,470 findings now include 115 In Progress, one Done and 2,354 To Do.

The eight implementations passed 826 tests together on SQLite and native PostgreSQL. A wider run alongside the preceding 21 PRs passed 975 tests. Both runs had zero skips and retained every generated OpenAPI path and schema from dev at 8c0c7b72a43f. All 406 pairs of the 29 published PRs merged identically in either order on shared files. The final prompt export suite passed 32 tests after its last property-test refinement. Separate Companion runs reproduced 16 failures and two setup errors on unchanged dev. Separate suite exceptions include one optional spaCy skip in Claims and one fresh PostgreSQL Scheduler bootstrap skip that passes alongside PR #3826. The implementation PRs remain open for review.
Four regular PRs target dev. [#3888](https://github.com/rmusser01/tldw_server/pull/3888) restores authored prompt history with its original keywords and structured definition. [#3889](https://github.com/rmusser01/tldw_server/pull/3889) recovers scheduled backup handoffs and replays committed results. [#3890](https://github.com/rmusser01/tldw_server/pull/3890) preserves MediaWiki import progress and staged-file ownership through cancellation. [#3891](https://github.com/rmusser01/tldw_server/pull/3891) closes the Embeddings monitor producer before Redis on disconnect and resolves the recurrence of TASK-13 found while testing Research #3886. The nine synchronized task records include eight original findings and the separate historical TASK-13. Of the 2,470 original findings, 123 are In Progress, one is Done and 2,346 are To Do. These eight await merge.

All 667 combined HTTP, worker, SQLite, PostgreSQL and Redis regression cases passed with zero skips on the final implementation composed with the previous 29 PRs and dev at 18b774abd674. All 528 pairs of the 33 final heads merged identically on shared paths. MediaWiki and Embeddings share the same transport code and either PR can land first. The final OpenAPI paths and schemas matched the independently verified prompt-history contract byte for byte. Its sole API addition on this batch is five optional fields on PromptVersionResponse. Real TypeScript generation and compilation accept both older and richer clients.

The backup group passed 1,296 related cases. A crash between filesystem mutation and a durable success receipt can repeat archive creation or retention. MediaWiki passed 134 focused checks and its offline ingestion unit suite passed 713 with eight optional librosa skips and one expected YARA failure. Its wider discovery run stopped during an unrelated speech-model download. Embeddings passed 239 native Redis checks plus a real HTTP disconnect test. Historical prompt versions without recorded keyword membership remain readable and return HTTP 409 on restore. The next group preflights reproduced uncommitted prompt keyword edits, omitted annotation fields overwriting saved values and loss of source text during chunking.
Four more regular PRs target dev. [#3892](https://github.com/rmusser01/tldw_server/pull/3892) preserves omitted document and reading annotation fields, clears nullable fields on explicit null, and records only real changes. [#3893](https://github.com/rmusser01/tldw_server/pull/3893) commits each prompt keyword edit with its sync events and respects concurrent writers. [#3894](https://github.com/rmusser01/tldw_server/pull/3894) preserves sentence text and offsets when optional tokenizers fail or return incomplete results. [#3895](https://github.com/rmusser01/tldw_server/pull/3895) restores complete source coverage, bounds oversized AST and heuristic code chunks and uses the existing line index. All seven original backlog-py records match their published branches and remain In Progress pending merge. The original 2,470 findings now include 130 In Progress, one Done and 2,339 To Do.

The final 37 proposed branches, including the preceding 33, compose on dev at 484e0109c6ed. The combined selection passed 393 tests with zero skips on SQLite, PostgreSQL 18, Redis and the native sentence tokenizers. All 666 pairs merged identically in both orders on shared files. Chat PR #3611 changed dev during verification. Prompt-history PR #3888 was reconciled, and its 140 chat/prompt-history cases passed. The complete export from all 37 branches matches the reconciled schema, retains every dev path and schema, adds only the five optional prompt-history fields and passes the fingerprint and TypeScript path checks. The full new dev export independently has a different checked-in fingerprint; the reconciled branch pins the actual generated result.

The annotation branch passed 423 related tests, the prompt keyword branch passed 1,520 and the code-chunking branch passed 883 standard checks plus the native Thai control. Seven native sentence controls failed on current clean dev. Four pass with #3894 and three async buffer-boundary cases still reproduce with the combined fixes; their exact test names were added to TASK-15721.2215. The current annotation changes also compose with #3882 and #3768. Older draft #2903 will need its separate revision-clock update reconciled with the nullable highlight edits. All sixteen implementation PRs #3880 through #3895 remain open independently against dev, covering 35 original findings and the separate recurring TASK-13.
Eight more audit findings are implemented across four open dev PRs. [#3896](https://github.com/rmusser01/tldw_server/pull/3896) keeps annotation acknowledgement and validation within the write transaction. [#3897](https://github.com/rmusser01/tldw_server/pull/3897) preserves generated evaluation batches and atomically publishes owner-scoped, approved datasets. [#3898](https://github.com/rmusser01/tldw_server/pull/3898) preserves source units across file and async reads. [#3899](https://github.com/rmusser01/tldw_server/pull/3899) preserves JSON source values and XML content, ranges and ancestry. All four merged cleanly into an isolated integration checkout with the preceding 37 audit heads and dev d9e1ff2f4f. All 1,168 combined tests passed, including PostgreSQL 18, optional native tokenizers and the public Chunker cache method. All eight original task records match their PR heads. Central status at this checkpoint was 2,331 To Do, 138 In Progress and one Done out of 2,470 original findings. The four PRs remain open for review and merge.
Published four independent dev PRs for eight original findings: [chat metadata and settings #3900](https://github.com/rmusser01/tldw_server/pull/3900), [atomic Collections tags and detail reads #3901](https://github.com/rmusser01/tldw_server/pull/3901), [study history and atomic turns #3902](https://github.com/rmusser01/tldw_server/pull/3902), and [organization budget persistence and effective limits #3903](https://github.com/rmusser01/tldw_server/pull/3903). TASK-15721.1355 was already fixed on dev by 1e78e0cb33 and was verified with four native concurrent controls; the other seven records remain In Progress pending merge. Each original record matches its implementation branch, including acceptance, verification and PR links. The audit now has 2,323 To Do, 145 In Progress and 2 Done across 2,470 original findings.

The integrated 45-PR suite passed 1,878 tests on SQLite and real PostgreSQL 18, with one SQLite-specific lifetime scenario skipped on PostgreSQL. After the final guarded study-counter update, all 118 study contract/service cases passed on all 45 final heads and all 1,263 standalone study, quiz and moderation cases passed. All 990 PR pairs merge their shared files identically in either order. The canonical API still exposes 2,158 paths and 3,349 schemas. This group retains the fingerprint from the prior 41-PR integration. Human-authored Change summaries remain reserved on all four PRs.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Audited 2,839 of 2,839 files at 6fb5d1cbf21f46f78d6bb77609f7bef3f47091b2 across all 14 feature groups. 2,512 verified observations map to 2,470 audit child tasks and 5 pre-existing Backlog tasks. DOC-1 is the reproducible manifest, DOC-2 links coverage and ID dispositions, and DOC-3 records shared behavior, workload measurements, test boundaries and uncertain leads. All audit child tasks have verified IDs, To Do status, priority and regression criteria. The pinned router and utility selection passed 239 tests. Targeted module checks and results are in DOC-3. Bandit examined the Backlog-only scope and found no Python lines. PostgreSQL and hosted provider execution were outside the evidence used.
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
