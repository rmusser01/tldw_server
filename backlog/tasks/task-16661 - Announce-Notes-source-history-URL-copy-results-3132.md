---
id: TASK-16661
title: Announce Notes source history URL copy results (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Do not report success when clipboard access is missing or silently ignore rejected writes. Keep retained references inert.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each source reports its own copy result without moving keyboard focus.
- [x] #2 Unavailable and denied writes show a manual copy hint, and a retry can succeed.
- [x] #3 Obsolete results cannot leak to a replacement URL.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Notes source history reuses the shared copy hook and live status. Three regression tests failed before implementation. bunx vitest run KnowledgeNoteHistory useCopyFeedback knowledge-note-provenance passed 55 tests in 4 files. Chromium at 390 and 1280px verified denied writes, retry, exact URL, keyboard focus, late results and inert text. Scoped TypeScript, shared hooks, strict TypeScript, strict ratchet, Chat and Notes copy lint and diff checks passed. Chromium used a simulated clipboard. No native screen reader session. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Report actual clipboard results independently for each Notes source URL, show manual copy guidance on failure and keep the button label stable.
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
