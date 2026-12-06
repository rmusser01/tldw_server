---
id: TASK-15928
title: Save Research Workspace selection using the reconciled server source IDs
status: Done
labels:
- webui
- research
- bug
references:
- https://github.com/rmusser01/tldw_server/pull/3797
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A local source can have a different ID from an existing server row for the same media. Reconciliation skips the duplicate but saves the local ID as the complete selection. The SQLite store clears the selected server row. Resolve selected aliases using the same authoritative matches and successful creates before comparing or sending the selection.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 With local-11 and server-22 sharing media 77, an already selected server row remains selected without a write or version change. When a write is needed, send server-22 only once.
- [x] #2 Prefer exact source IDs over media matches. Use successful creation results, deduplicate local aliases in selection order, and preserve intended deselection, failed creation handling, invalid-media behavior and existing unknown-ID synchronization.
- [x] #3 Prove behavior through the mounted workspace and production backend persistence, including no extra creates or repeat selection writes when canonical selection already matches.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Historical TASK-15723.212 belongs to #3732. On dev 99bb66c1ae, a production reconciliation against SQLite observed server-22 selected at version 1, zero creates, no errors and an outgoing [local-11], leaving server-22 unselected at version 2. TASK-478.4 addresses existing selection/status rules but does not cover aliases. Checked all 147 open PRs and every changed file; exact heads #3509, #3159, #3071 and #3020 all still submitted the original IDs. ADR required: no. This uses the existing workspace source identity, media deduplication and owner-scoped selection API. Plan: extend helper and mounted tests first, translate alias IDs at the reconcile boundary, verify real persistence and publish independently.
Six permanent regressions failed before the fix. The final Research Workspace and client run passed all 1,461 tests across 77 files, including 91 tests across the three directly affected files. Three mounted workbench and real WebUI client cases against the FastAPI router with isolated SQLite verified the existing server-22 stayed selected at revision 1 with zero creates or selection writes, switching selected only server-22, and intentional clearing sent an empty array. The unpatched persistence case sent local-11 and cleared server-22 at revision 2. Three existing source endpoint tests and four task-format checks also passed. Scoped TypeScript passed. ESLint had zero errors and the same five existing test-fixture warnings as dev. Bandit found no applicable Python files in the changed TypeScript scope. Public, storage and permission contracts are unchanged.
Implementation fd66edde1897aeb5390495de2accf84b59d5179c was published against dev in PR #3797. The original audit finding is TASK-15723.212 in PR #3732.
PR #3797 was originally filed as TASK-15790. Renumbered to TASK-15928 during integration because dev already uses TASK-15790 for a separate merge-queue CI task.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Research Workspace now resolves local selections to their persisted IDs before comparing or saving. Exact source matches win, successful creates contribute their returned IDs, and the existing selected row wins when duplicate persisted rows share a media ID. The final selection preserves order, removes duplicate aliases and keeps explicit deselection and partial failures compatible. Six regression tests cover the mounted workspace and reconciliation edge cases. All 1,461 Research Workspace and client tests passed, and three live UI-to-SQLite cases verified stored selections.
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
