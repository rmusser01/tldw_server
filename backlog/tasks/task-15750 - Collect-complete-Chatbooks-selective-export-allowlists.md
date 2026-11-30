---
id: TASK-15750
title: Collect complete Chatbooks selective export allowlists
status: Done
labels:
- webui
- chatbooks
- data-integrity
references:
- TASK-15723.307
- https://github.com/rmusser01/tldw_server/pull/3732
- Docs/ADR/069-frontend-api-contract-package.md
- apps/packages/ui/src/services/chatbook-export-selection.ts
- apps/packages/ui/src/components/Option/Chatbooks/ChatbooksPlaygroundPage.tsx
- apps/packages/ui/src/components/Option/Chatbooks/__tests__/ChatbooksPlaygroundPage.backup-all.test.tsx
- apps/packages/ui/src/services/__tests__/chatbook-export-selection.test.ts
- tldw_Server_API/app/api/v1/endpoints/evaluations/evaluations_crud.py
- tldw_Server_API/app/api/v1/endpoints/chat_documents.py
- tldw_Server_API/app/api/v1/schemas/chatbook_schemas.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Selecting Include all for a Chatbooks content type can silently export the first page and omit later records. Resolve each selected category against the canonical API listing contract before submitting an explicit allowlist. Follows TASK-15723.307 in PR #3732.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The normal custom export includes every distinct ID selected across all nine supported categories, including cursor-based evaluations, offset-based documents, prompts and more than 50 ordinary pages.
- [x] #2 A failed, incomplete or repeating page prevents export and permits a fresh retry. Explicit IDs, full account backup and imports retain their request contracts.
- [x] #3 Verify the actual export workflow, both WebUI routes, the relevant server contracts and scoped type and regression checks.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Reproduced on origin/dev 0cb8fe10f705ab2b14e46925783c4fdc49b53a51. The mounted selective form exported 10,000 of 10,001 conversations, 10 of 101 prompts, 100 of 101 evaluations and 200 of 201 generated documents. Two world books and two dictionaries produced empty allowlists because the server uses world_books and dictionaries response fields. Notes, characters and media crossed their page boundaries successfully in the same fixture. Three additional runs issued an export from the first evaluation page when the next page would fail or its cursor was missing or repeated.

The shared form now collects a fresh allowlist for each export attempt. The service consumes offset listings for conversations, notes, characters and generated documents, page numbers for media and prompts, opaque cursors for evaluations, and complete lists for world books and dictionaries. Include all requests disabled world books and inactive dictionaries as well. Embeddings remain explicitly selected. The generated frontend ClientPath contract checks all nine source paths, and the component's five removed endpoint literals reduce its existing lint allowance from 14 to 9.

Only distinct IDs accumulate across pages. Missing rows or identifiers, skipped media records, conflicting totals, stalled pagination and failed requests stop submission. The form retains the selection, reports the cause with a retry or alternate choice, and starts a new enumeration on retry. In the server's generated-document endpoint, offset is capped at 10,000 and page size at 200. A 10,201-document fixture reached the subsequent rejected offset, reported recovery, and issued zero export requests.

The unchanged baseline passed 46 existing tests across seven shared suites. The final branch passed 58 tests across eight shared suites, including all custom selection, error, retry and explicit-ID controls together with existing full-account backup, import, settings, job and API client tests. Both mounted Next routes, /chatbooks and /chatbooks-playground, separately produced 101 distinct evaluation IDs. Nine server allowlist and full-account contract tests, two evaluation listing tests and two generated-document listing tests passed. Scoped TypeScript and ESLint passed. Lint reported 35 inherited warnings, down from 40 on dev. Both new service files passed Prettier. The English web and extension messages match the rendered fallback. Bandit targets Python and could not parse the four changed TypeScript/TSX sources; the change includes no Python.

The review covered 113 open pull requests with complete file inventories for large PRs. PR #3480 changes the synchronous import response and its identity mappings. The ADR assessment identified proposed ADR-069 as the applicable frontend API path contract. This repair preserves the current selective-export request schema and adds no durable architecture decision.
Published against dev in https://github.com/rmusser01/tldw_server/pull/3762.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Selective Chatbooks exports now collect complete, deduplicated category allowlists across real API pages. The form keeps the selected content available for retry when it cannot verify completeness. Both route aliases, explicit selections and the separate full-account backup and import workflows passed their checks.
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
