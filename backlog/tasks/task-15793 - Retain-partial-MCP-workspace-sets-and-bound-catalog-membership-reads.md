---
id: TASK-15793
title: Retain partial MCP workspace sets and bound catalog membership reads
status: Done
labels:
- webui
- mcp
- performance
- bug
references:
- https://github.com/rmusser01/tldw_server/pull/3803
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Workspace Sets discards the ID of a successfully created set when a later member write fails. Retrying can duplicate the set and existing memberships. The catalog also reads every set in separate requests and lets one failure erase unrelated rows. Keep the saved set and intended edits, reconcile only outstanding member changes, and share scope-filtered membership with the catalog so focused workspace lookup stays accurate.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 For personal and shared sets, a partial member save and retry create one set, preserve intended membership, and write only missing adds or removes. Conflicting or failed refreshes cannot erase the draft.
- [x] #2 Opening catalogs of 12 and 100 sets has a constant browser request bound and preserves visible scope, membership, readiness and the focused workspace across all rows. An individual membership failure remains retryable without removing other rows.
- [x] #3 Verify drill-through, editing and deletion, real authenticated membership persistence, frontend regressions and generated API contract drift.
- [x] #4 PostgreSQL and SQLite return the ID of the object actually inserted, including shared scope. The first successful INSERT cannot be hidden behind an untyped follow-up name lookup.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Historical TASK-15723.308 and TASK-15723.309 are in #3732. At dev 99bb66c1ae, WorkspaceSetsTab eagerly loads each membership and keeps a successful create ID only in its save closure. Complete diffs of 149 open PRs showed no owner. #3269 changes only external server refresh in the same backend file. TASK-478.21 and TASK-478.27 cover existing focus handoff and scoped membership authorization. ADR required: no. ADR-052 governs MCP admin claims. The change reuses existing visible scopes and mutations and extends only catalog metadata. Stages: reproduce partial mutation and broad catalog reads, implement canonical retry and bounded catalog results, verify persistence and published client behavior.
The official PostgreSQL 18 isolated fixture exposed an additional failure in the receipt required by the editor. McpHubRepo.create_workspace_set_object committed the INSERT and then failed to prepare its name and nullable-scope lookup with asyncpg IndeterminateDatatypeError on parameter 3. Return the per-insert identity using existing repository patterns, verified with a permanent authenticated route regression.
The PostgreSQL creation receipt fix exposed a second existing driver mismatch in the same user workflow. The member DELETE committed but returned 404 because asyncpg reports DELETE 1. Check both set and member DELETE acknowledgements against the existing McpHubRepo._command_touched_rows helper, including repeated removal.
Mounted dev probes observed 14/102 initial requests for 12/100 sets and two create calls with both members retried after one failed write. The optional include_members catalog now makes both sizes exactly two browser GETs, one for objects and one for the registry. SQLite confirmed one membership query for the non-empty visible scope at both sizes, a hidden owner remained absent, metadata-only callers omitted the IDs, and unavailable bulk membership preserved every row for individual retry. Existing readiness still resolves each member through its trusted root.
Verification passed 223 MCP Hub UI tests across 24 files, 76 related backend tests, four task format checks, and a separate real authenticated PostgreSQL 18 test on the official isolated database fixture. On PostgreSQL, the two inserts with the same name in different scopes returned the correct distinct IDs and member and object deletion both returned 200 then 404 on repeat. Previously the first insert committed and the ID query failed on its untyped third parameter. Both successful deletions previously returned 404. The native Chromium keyboard journey using the real FastAPI/SQLite endpoints rendered the focused workspace on the last of 100 rows, confirmed a single object POST, one successful first member, one failed plus one successful second member, then changed membership and deleted the set. The shipped OpenAPI fingerprint and path union, scoped TypeScript, ESLint and production Bandit passed. Ruff retained four baseline findings and the fixture Bandit check matched its nine existing test-fixture warnings.
Implementation 83f2a7f90a95d47c0bba8e90907ee9e890a3d0d7 is published against dev in PR #3803. The frozen audit records TASK-15723.308 and TASK-15723.309 are in #3732.
Resolved the merge conflict against dev at 37c94bba522a by regenerating the OpenAPI fingerprint from the combined backend. The independent export reproduced 7d7478957304 and confirmed the committed path union. The focused checks passed 3 backend cases and 26 mounted UI cases. The backend count includes 1 cases in the PostgreSQL 18 fixture run.
When selected for the dev merge queue, integrated dev 2793ea2247f9 and verified the generated OpenAPI fingerprint 5109d51ae993 and its committed path list.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Workspace Sets retains the assigned object ID and the draft after partial membership saves. It reconciles actual IDs before a retry, waits for outstanding mutations, and skips completed object or member writes. Focused lookup uses an opt-in, scope-filtered membership summary, with independent recovery for missing details and the shared registry. The normal route forwards the Research Workspace focus. PostgreSQL and SQLite now return the inserted object identity and correctly acknowledge membership and set removal.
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
