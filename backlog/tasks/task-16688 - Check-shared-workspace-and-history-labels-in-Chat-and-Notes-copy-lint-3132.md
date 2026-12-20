---
id: TASK-16688
title: Check shared workspace and history labels in Chat and Notes copy lint (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The required workflow runs both guards for both clients but several shared English sections and root-level history plural forms bypass the glossary.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Cover workspace controls, shortcuts, header navigation and Chat history outcomes in full and changed-copy checks.
- [x] #2 Check plural catalog variants while preserving unrelated copy, valid interpolation and support text.
- [x] #3 Verify required workflow routing and run both Chat and Notes lint gates against the repository.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This extends the existing glossary and changes recovery wording without changing architecture. Red tests reproduced both gaps. node --test apps/packages/ui/scripts/check-chat-notes-copy.test.mjs passed 16 tests. Copy checks passed with --all and origin/dev. From apps/packages/ui, bunx vitest run --maxWorkers=2 chat-error-message.test Message.error-recovery.integration chat-notes-color-classes.guard passed 223 tests. Playwright Chromium checked the real image-save error formatter against both English catalogs. python -m pytest -q tldw_Server_API/tests/CI/test_frontend_required_workflow.py -k chat_and_notes passed 2 tests and classify_paths routed WebUI, UI and extension samples to frontend checks. Shared hooks passed 7024 files, strict TS project and scoped compilation passed, strict ratchet passed 30 files. No native screen reader session. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Check shared controls and plural Chat history labels in changed and full catalogs. Explain image storage failures without exposing a build identifier.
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
