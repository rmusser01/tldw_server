---
id: TASK-15753
title: Keep typed Data Tables sources distinct and browse documents before pagination
status: Done
labels:
- webui
- data-tables
- regression
references:
- TASK-15723.223
- TASK-15723.224
- https://github.com/rmusser01/tldw_server/pull/3732
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Fix the source identity and blank document browsing defects recorded in TASK-15723.223 and TASK-15723.224. A source is identified by its type and ID in the existing generation API. The document picker needs to apply its existing six media types before the server paginates.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A prefilled chat, a document and a RAG query with ID 42 can be selected together, listed and submitted in order with their original types. Removing one leaves the others and selecting the same typed source twice still deduplicates.
- [x] #2 An older PDF remains discoverable among 50 newer videos without entering search text. Blank and typed searches use the correct bounded, cancellable filtered endpoint. A document-free result stays empty.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
At dev 0cb8fe10f7, a real FastAPI media router and temporary SQLite MediaDatabase returned 50 videos from a mixed 57-row library. The same server returned all six document-like types when sent the media_types filter without a query, and just the relevant PDF for a title/content search. A videos-only result was empty. The DataTableGenerateRequest schema accepts chat, document and rag_query with the same source ID. All 114 open PR file inventories were compared; none edits the picker, source store or GenerationPanel or holds TASK-15753.
Stacked on the shared debounce change cf532d204c. Before implementation the mounted UI showed the document as selected once a chat had the same ID, the store dropped two of three saved typed records, and the older PDF was invisible behind 50 videos. The cancellation and empty-state controls already passed. The API accepts each source_type/source_id pair and Media POST search accepts fields=title/content, optional query, media_types, page and results_per_page. GET list has no type filter. Keep the existing picker’s six media categories and its 50-result limit, selections, prefills, authentication and 300 ms debounce. The accepted ADR-023 (Docs/ADR/023-data-tables-backend-storage-jobs-and-exports.md) governs source snapshots and generation. No new ADR is needed because neither the API, database schema, source identifiers nor Jobs ownership changes.
Published together with the settled-query picker in https://github.com/rmusser01/tldw_server/pull/3764 against dev.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Resolved TASK-15723.223 and TASK-15723.224 on top of the shared source-search debounce. Selection, removal, picker rows and the generation summary now use type and ID together. The input shape, order, snapshots, chat prefilling and generation payload retain the existing public formats. Document browsing uses POST /api/v1/media/search, with optional query, title/content fields, the existing document/pdf/ebook/email/code/html types, page 1, 50 results, and the originating AbortSignal. The server filters by stored media type before limiting results. Named searches preserve the same fields and filters; unfiltered browsing retains the existing descending last-modified/ID ordering. No backend API or schema change was needed.

Three of five new controls failed on cf532d204c before implementation. All five now pass, including stored IDs containing a colon, exact duplicate suppression, targeted removal, a 51-row library and cancellation. All 80 nearby UI, store, generation service and debounce tests passed in 19 files. A native Chromium run through the real Next Data Tables wizard with controlled HTTP responses submitted chat, document and RAG query with source_id 42 in selection order; the PDF was older than 50 videos. The browser check stops at the generation request. The real FastAPI media routes and isolated SQLite database separately confirmed the six kinds, the empty case, the text search and the unfiltered 50-row false negative. Existing media search request-model and Data Tables API suites passed all 50 cases. Captured snapshots and other saved source fields are read in their existing format. Scoped TypeScript and ESLint passed, as did new-suite formatting and whitespace checks. Bandit found no Python files in the frontend change.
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
