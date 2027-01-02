---
id: TASK-16766
title: Open saved Chat through the history route in keyboard reading checks (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A one-shot open event during mobile startup intermittently leaves the full-page reading test in New Chat. Use the persisted selection route to exercise actual saved conversation navigation.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Open a 120-message conversation in phone layout through the supported full-page route.
- [x] #2 Preserve all reading, announcement and focus checks on both surfaces.
- [x] #3 Repeat packaged light and dark checks without retries.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuse the history-selection fixture route and check live regions from document startup. The existing Chromium light-mode case failed at the Skip to messages assertion with New Chat still open.
Packaged Chromium playwright test tests/e2e/sidepanel-chat-reading.spec.ts --workers=1 --retries=0 --repeat-each=2 passed all 12 cases. Full-page history uses historyUrl. The side-panel stored-tab fixture opened New chat in both themes, so the panel retains its live open-history event. Shared hooks lint, strict TypeScript and ratchet passed. Standalone tsc reports the same seven imported fixture errors on HEAD and working code, zero in this spec. No Python for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Load the saved Chat route on full-page startup and monitor announcements from page initialization through the next completed reply.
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
