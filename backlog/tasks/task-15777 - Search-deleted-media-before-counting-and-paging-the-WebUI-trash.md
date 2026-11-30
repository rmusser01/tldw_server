---
id: TASK-15777
title: Search deleted media before counting and paging the WebUI trash
status: Done
labels:
- webui
- media
- pagination
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The WebUI sends a request on each input event and filters its current 20 items. The trash endpoint ignores the supplied query. A person looking for an older item can see an empty result even when the item remains restorable. Search the owner’s deleted rows before counting and paging, and scope rendered rows and bulk selection to the active query.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Title, type, ID and existing URL substring matches are searched across deleted media only. Counts and pages agree and existing unfiltered callers still work.
- [x] #2 Typing six characters sends only one settled read after the initial list. An old response cannot expose stale actions. Clearing the query and restoring a selected result update the list and count.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Baseline 99bb66c1ae still sends the search string on every input event without a corresponding endpoint argument. Three stages: capture the UI and SQLite route failures, implement search in the existing read abstraction and Query flow, then verify the contract, legacy callers and UI actions. No new durable architecture decision is needed. The API change is optional and follows the existing media list and pagination conventions.
The real SQLite API and mounted Query tests failed on 99bb66c1ae: the search returned twenty unrelated rows and six characters triggered six reads after initial load. A restricted shared PostgreSQL fixture returned both organization members’ trashed IDs before the owner predicate. The UI now retires canceled reads, selections, outstanding confirmations and undispatched bulk requests when the search or page changes. An interrupted mutation refreshes cached trash queries because individual writes may have completed.
Verification passed: 329 backend tests with PostgreSQL required, 17 mounted trash/debounce tests, and the focused TypeScript compiler. Tests include SQLite file, memory and transaction connections, real FastAPI 304 and ETag changes, restore and clear, a restricted PostgreSQL empty operation preserving another member’s trashed item, and adapters with optional or omitted search. The OpenAPI 3.12 exporter verified the fingerprint and unchanged path union; only the optional GET /api/v1/media/trash search parameter changed. Production Bandit reported zero issues. Ruff and scoped ESLint retained only pre-existing diagnostics. Whole-package TypeScript reports two errors in unchanged Watchlists fixtures (pipeline-wizard-sources and run-notifications).
This change and its verification are in https://github.com/rmusser01/tldw_server/pull/3789 against dev.
Resolved the merge conflict against dev at 37c94bba522a by regenerating the OpenAPI fingerprint from the combined backend. The independent export reproduced 238510b24e42 and confirmed the committed path union. The focused checks passed 6 backend cases and 15 mounted UI cases. The backend count includes 1 cases in the PostgreSQL 18 fixture run.
When selected for the dev merge queue, integrated dev ed36f0dfe21f and verified the generated OpenAPI fingerprint 8b7c8df7e4ab and its committed path list.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Media trash searches the current owner’s deleted rows by title, type, string ID or stored source URL before counting and paging. The WebUI waits for the settled term, renders the matching server page and keeps destructive actions tied to it. Clearing the filter returns to unfiltered results. Completing or interrupting a mutation refreshes cached trash lists. Existing callers can omit search and reuse conditional ETags. Audit source TASK-15723.110.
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
