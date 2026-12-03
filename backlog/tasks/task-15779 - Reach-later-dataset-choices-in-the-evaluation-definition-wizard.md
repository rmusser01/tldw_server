---
id: TASK-15779
title: Reach later dataset choices in the evaluation definition wizard
status: Done
labels:
- webui
- evaluations
- bug
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The optional dataset selector in the create/edit evaluation wizard receives only the first 50 rows. The separate Evaluations and Datasets catalog paging work does not provide later choices inside this form. Let a user retrieve later choices, keep their current selection and submit the intended dataset ID on create and edit.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Open the shipped create wizard with 51 datasets, retrieve the next bounded page on demand and submit the 51st dataset ID. A one-page catalog issues no extra page request.
- [x] #2 In an edit, retain the current bound ID and other entered fields while loading choices. A rejected later page can be retried in place without losing earlier options or permitting a failed page to appear complete.
- [x] #3 Cover a terminal page, repeated activation or changing data between offset pages; never emit duplicate selectable IDs or fetch subsequent pages without an explicit action.
- [x] #4 An authenticated PATCH persists a new owned dataset and a subsequent GET returns it. Omitted dataset_id retains the current attachment; an explicit clear detaches it; missing or foreign dataset IDs leave the evaluation unchanged. Refresh the governed OpenAPI fingerprint.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Separate follow-up to historical TASK-15723.228 and implementation TASK-15775. Current dev 99bb66c1ae and the matching open PR #3269 at 81b0bb5836 both feed only useDatasetsList() into CreateEvaluationWizard. Examined all 134 open PR heads and paths, including paginated lists for large PRs. ADR required: no. This is a consumer of the existing dataset limit/offset endpoint and ordinary form ownership. Plan: reproduce through mounted create/edit flows and transport, add bounded incremental choices and retries, then run adjacent and native verification.
Traced PATCH through UpdateEvaluationRequest to the DB-accepted dataset_id field. The previous request schema discarded a dataset change. The owner approved an additive PATCH field using the existing scoped dataset lookup. Governing OpenAPI contract artifacts follow ADR-069.
The separate catalog-tab change is PR #3783. The first mounted create/edit probes could only request offset 0. On prior dev, an authenticated wizard-shaped PATCH with an owned new dataset and a description returned 200 with the old dataset ID; a dataset-only PATCH returned 404. The repaired route passed 11/11 CRUD cases, and the same update/readback regression passed on SQLite and PostgreSQL 18 using distinct project-fixture databases. Tests covered omitted fields, explicit null, and missing/foreign IDs without partial writes. Both native Chromium workflows submitted the 51st ID and the edit recovered after repeated 503 responses. All seven new service-backed mounted regressions passed at the standard timeout. The locked Python 3.12 export matched dev, then passed fingerprint and 2,158-path checks after the additive field; the complete exported schemas differ only at UpdateEvaluationRequest.dataset_id. Changes to the rich TypeScript schema are generated and ignored under ADR-069. The Chrome HTTP fixture and backend tests run separately.
Final verification passed all 177 evaluations UI tests in 28 files at the repository timeout, including seven service-backed wizard regressions. A separate serial run passed all 27 cases in the new tests and the two timing-sensitive adjacent suites. Both real Next.js Chromium workflows passed. TypeScript passed on the changed UI scope and ESLint reported zero errors. The eight Ruff diagnostics also occurred on dev. Scoped Bandit found zero production issues and the same three fixture findings in tests as dev. The canonical task-format suite passed 4/4. A three-way text merge with the separate catalog-tabs PR applied all three overlapping source files without conflicts.
Review, database readback and the two browser journeys are published in https://github.com/rmusser01/tldw_server/pull/3790 against dev.
Resolved the merge conflict against dev at 37c94bba522a by regenerating the OpenAPI fingerprint from the combined backend. The independent export reproduced 112e190a65e6 and confirmed the committed path union. The focused checks passed 2 backend cases and 15 mounted UI cases.
When selected for the dev merge queue, integrated dev 5f1c842c0ecf and verified the generated OpenAPI fingerprint a44300984b28 and its committed path list.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The definition wizard requests datasets when opened and offers additional 50-row pages on demand. Earlier options and entered fields survive a failed page request, and a retry resumes that page. Options remain unique across page boundaries. Create and edit can submit the 51st dataset. An authenticated edit persists a changed owned dataset, detaches on explicit null, and retains the attachment on an unrelated edit. A missing or foreign dataset returns 404 before applying changes. Regenerated the tracked OpenAPI fingerprint for the additive PATCH field, with the existing 2,158 public paths intact.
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
