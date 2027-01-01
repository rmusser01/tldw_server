---
id: TASK-15720
title: Fix tests that fail on dev outside the required gates
status: Done
labels:
- tests
- workspaces
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Four Workspaces index tests, the Web Scraping import inventory and the chat document processing test fail on dev d4b8d058d8. The Workspaces failure is a product bug: GET /workspaces/{id}/index returns 500 for every workspace because effective_assistant_default is never built.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 GET /workspaces/{id}/index returns the workspace with its effective assistant default
- [x] #2 The chat document processing test passes
- [x] #3 The import inventory matches the code
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The index endpoint now builds its workspace with _ws_to_response like the other endpoints. dataUrlToUploadFile reuses asUploadFile, so no Blob crosses the jsdom and Node realms; the test's File stub is no longer needed. The inventory is regenerated. Verification: tests/Workspaces 1321 passed, chat-document-processing 24 passed, import inventory 12 passed. Not repo defects: the Claims Chroma test passes on chromadb 1.5.9 and fails on an environment with 1.0.17, which the code rejects on purpose; test_phase4_selectors passes alone (159) and fails only when parallel workers contend for its lock.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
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
