---
id: TASK-15761
title: Page Kanban boards and recover from gallery or detail load errors
status: Done
labels:
- webui
- kanban
- pagination
references:
- TASK-15723.319
- TASK-15723.320
- Docs/ADR/069-frontend-api-contract-package.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The Kanban gallery treats denied and failed loads as empty. The selector and archive stop at their first page. Restore clear and independently recoverable gallery, detail and archive states and make older boards selectable without changing the account's access. Repairs TASK-15723.319 and TASK-15723.320.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Announce denied, failed and missing boards distinctly; preserve successful empty creation and provide keyboard recovery.
- [x] #2 Reach active board 101 in the gallery and selector, show the authoritative count, and restore archived boards beyond the first 200 mixed records.
- [x] #3 Keep requests and displayed boards bounded, preserve selected details across browsing, and retain the prior page on continuation failure. Verify against canonical endpoints and a mounted workspace.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan: reproduce current route states and API pages, implement local gallery and archive paging with owner-scoped query keys, verify current access and keyboard recovery. ADR required: no. Existing per-account Kanban queries and bounded offset API apply.
Baseline 99bb66c1aeccc52329ca2117c362d2a9dbd0aeb8. The eight original mounted cases failed before implementation. A 403 rendered onboarding, gallery and selected-board errors offered no recovery, and only the first 100 active and first 200 mixed boards were requested. The real DB fixture uses the supported KANBAN_MAX_BOARDS_PER_USER setting because the default quota is 50. The board-name regression first returned an unfiltered total of 202 for its single match. A StrictMode mount and a failed refresh of a previously empty gallery each failed independently before their corrections.
The owner-scoped active gallery and selector use the same 100-row page. The archive drawer requests 50 archived boards per user action. Empty, denied, missing, and transient outcomes are announced separately. A failed continuation retains the last successful page. Users can submit a literal board-name substring across all active pages, return focus to the selector after a missing detail, and restore the last archive on a page. Optional API filters share the existing per-owner/deleted predicates for both totals and rows. An ID tie-breaker makes equal update timestamps deterministic. StrictMode reactivates the owned client before descendant query subscriptions reconnect. Existing quotas and authorization continue to apply.
Verification: 85 Vitest cases passed across 11 Kanban UI and service suites, including 11 new mounted cases. All 128 Kanban database tests and seven selected canonical API tests passed. Chromium exercised the real Next route, FastAPI and SQLite with 201 active and 201 archived boards and synthetic HTTP error responses. It retried 403 and 503 via keyboard, selected active row 101, retained it while browsing, returned focus on a missing detail, searched globally and restored archived row 201. The archive count became 200 and the active endpoint returned the restored board. Scoped TypeScript and the package ESLint gate passed. Bandit found zero production issues and zero new test findings. Ruff produced the same diagnostics as the base revision.
ADR assessment: the existing HTTP list and private database are unchanged in structure. ADR-069 documents the shared API contract. Python 3.12.12 generated the new canonical fingerprint beb6a5970a397189765bda3e22c772d399083afed4e609c34bd3771eb3d3cee3, the unchanged path union, and local rich types. The CI drift command passed with 2,158 paths and 3,349 schemas. No new ADR is needed.
Final verification passed on the complete Kanban API suite (138/138), the DB suite (128/128), and all 85 UI/service cases. The final route test used uninstrumented production components and native Chromium against 402 synthetic boards. The activated, missing and retry states use actual FastAPI response shapes; controlled 403/503/404 responses in the browser exercise unavailable and denied outcomes. The API test also verified a real 404 for a deleted board, separate per-owner databases, and escaping-free literal matching for % and _. Runtime versions included React 18.3.1, Next 16.1.4, Ant Design 6.2.1, and Vitest 4.0.18. No external data was used.
Submitted against dev in https://github.com/rmusser01/tldw_server/pull/3771. The source audit is PR #3732. The four Backlog format tests, canonical task check and unique-ID check passed.
Resolved the merge conflict against dev at 37c94bba522a by regenerating the OpenAPI fingerprint from the combined backend. The independent export reproduced e971915a7a1e and confirmed the committed path union. The focused checks passed 1 backend cases and 12 mounted UI cases.
When selected for the dev merge queue, integrated dev ac9a723585eb and verified the generated OpenAPI fingerprint 70ade16cb49b and its committed path list.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Users can find and open older boards from either the gallery or selector and restore older archived boards. Failed loads keep their place and give users a keyboard-accessible recovery action. Counts and searches use the complete authorized collection. Verification covered 351 UI, API and database tests plus a real Chromium workflow.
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
