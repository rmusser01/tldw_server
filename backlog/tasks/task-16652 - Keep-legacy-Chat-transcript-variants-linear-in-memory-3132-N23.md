---
id: TASK-16652
title: Keep legacy Chat transcript variants linear in memory (#3132 N23)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A confirmed legacy path with 20000 parentless messages allocates a copy of all same-role rows per message. Distinguish linear history from alternate responses and verify the full transcript.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Keep valid sibling navigation on graph history and avoid synthetic same-role variants on confirmed linear paths.
- [x] #2 Verify large history rendering and search.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses existing legacy projection ownership to distinguish genuine sibling replies. The red test found parentless user messages grouped as variants. bunx vitest run --maxWorkers=2 helpers.history-selection.test formatSelectedHistory.ux-contract.test branch-projection.test src/db/dexie/__tests__/history-selection.test.ts passed 270/270. playwright test e2e/workflows/chat-history-selection.spec.ts --grep 20001-row --project=chromium --workers=1 --retries=0 passed 3/3 with full IndexedDB comparisons. Shared hooks, strict tsc, strict ratchet, scoped UI type check and git diff --check passed. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Skip false sibling groups in reviewed legacy paths while retaining alternate replies created in the same projection. Prevents quadratic variant allocation for parentless histories.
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
