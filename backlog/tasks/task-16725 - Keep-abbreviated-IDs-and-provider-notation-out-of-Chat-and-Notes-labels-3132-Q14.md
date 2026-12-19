---
id: TASK-16725
title: Keep abbreviated IDs and provider notation out of Chat and Notes labels (#3132
  Q14)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Match the review UUID prefix rule and present model defaults without internal provider syntax in the Chat inspector and settings.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Reject UUID prefixes and provider IDs while allowing ordinary times, placeholders and support details.
- [x] #2 Use plain model default labels and explain when changes take effect across both English catalogs and UI fallbacks.
- [x] #3 Verify copy lint, Chat settings, inspector and browser output.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Extends the existing copy rules and clarifies catalog strings without changing how settings are stored.
Red lint fixture and two UI regressions reproduced missing checks and technical labels. node --test scripts/check-chat-notes-copy.test.mjs passed 19 tests. node scripts/check-chat-notes-copy.mjs --all and origin/dev both clean. Vitest run --maxWorkers=1 PlaygroundRuntimeInspector.first-slice.test.tsx Playground.horizon0d-retire-pro-and-state.test.tsx CurrentChatModelSettings.conversation-prompt.test.tsx passed 109 tests. Seven English catalog strings match across clients. Playwright Chrome fixture at 360px verified inspector and both extracted settings help variants using English copy. Scoped UI and frontend strict tsc, shared hooks lint (7030 files), strict ratchet (34 files), git diff --check passed. Copy lint covers known provider prefixes and excludes support details, interpolated values and ordinary local model tags. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Use plain model defaults and future reply wording. Flag shortened UUIDs and provider-qualified IDs while preserving search syntax and support copy.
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
