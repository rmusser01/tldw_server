---
id: TASK-16875
title: Prototype shared Notes and Chat list density behind a flag (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
S6 calls for a shared list density toggle. Use a default-off prototype on the existing saved chat and notes lists without changing their routes, selection model or ADR-151 workbench.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Offer the same keyboard accessible compact-row toggle on both lists only when explicitly enabled. Preserve default spacing and touch targets.
- [x] #2 Verify changes in both lists keep previews, selection and focus. Document how to trial the prototype and keep rollout gated on usability sessions.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. The trial preserves ADR-151 workbench boundaries. Docs/superpowers/plans/2026-12-16-3132-workspace-list-density.md records the steps, rationale and outstanding usability sessions. bunx vitest run --maxWorkers=2 NotesListPanel NotesSidebar ServerChatList ServerChatRow useFeatureFlags.rollout chat-notes-color-classes.guard.test.ts passed 229 tests following three red cases. Playwright Chrome with real WebUI storage adapter, seeded Notes panel and saved Chat row plus shared toggle at 320/375/768/1024/1920 verified default off, keyboard toggle, pressed state, touch sizing, 8px reduction, reversible sizing, chat selection and no horizontal overflow. Shared hooks, strict and scoped TypeScript, strict ratchet, copy lint and 5 tests, diff checks passed. No Python changes. No participant sessions conducted. Keep flag off.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Prototype Compact rows on both lists without remounting rows, removing content or storing user choices. Keep disabled by default.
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
