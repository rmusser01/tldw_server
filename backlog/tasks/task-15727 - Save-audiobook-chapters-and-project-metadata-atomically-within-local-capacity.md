---
id: TASK-15727
title: Save audiobook chapters and project metadata atomically within local capacity
status: Done
labels:
- webui
- audiobook
- persistence
references:
- TASK-15723.104
- https://github.com/rmusser01/tldw_server/pull/3732
- apps/tldw-frontend/__tests__/audiobook-project-persistence.test.tsx
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implement the current-dev repair for TASK-15723.104 from audit PR #3732. A full local asset store reports a newly generated chapter as durably completed without playable audio and counts existing replacement bytes twice.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 At the 200 MiB limit a failed new or multi-chapter save rejects, keeps the in-memory work and preserves previously durable project metadata and audio.
- [x] #2 An equal-size replacement at capacity succeeds. Failed replacements preserve the old playable chapter and concurrent saves keep the global limit.
- [x] #3 Through the public project hook, save and reload playable audio; recover old completed chapters with missing references and keep project creation and migration compatible.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This corrects local consistency inside existing IndexedDB tables and the 200 MiB asset quota without changing persistence architecture or schema. ADR-008 concerns a separate workspace store. Audit linkage: TASK-15723.104, https://github.com/rmusser01/tldw_server/pull/3732.
Reproduced five baseline failures with the real public project hook, Dexie, and an isolated IndexedDB implementation: partial saves, equal-size replacement, rollback after a rejected metadata write, cross-project quota contention and missing legacy assets. Verified that the live /audiobook-studio compatibility route reads the same local projects for migration. The legacy editor is exercised as a mounted component. The new fake-indexeddb dependency is test-only.
Verified 34/34 Vitest cases across seven suites. Nine cases exercise real Dexie tables through the public hook or compatibility storage helpers. A 200 MiB Blob fills the quota. An equal-size replacement PCM WAV reloads byte-for-byte, a larger replacement preserves it, interrupted writes roll back, and concurrent projects cannot overcommit. Manual and debounced saves expose a recovery action and a successful retry clears it.
Focused TypeScript compilation passed for all three changed production modules and their dependencies. ESLint passed for the touched shared UI and frontend files, Prettier passed for the new test, and git diff --check passed. Bandit found no Python source in the touched directories. The whole-app TypeScript run was interrupted after four minutes of contention. One existing rendering test timed out during concurrent broad compilation and passed with its unchanged default timeout in the final run. No live backend was needed for browser-local storage and no external services were contacted by the tests.
Published for review in https://github.com/rmusser01/tldw_server/pull/3739.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Audiobook saves now commit chapter audio and project metadata in one IndexedDB transaction. Replacements count only their byte delta and retain their asset ID. Failed saves leave generated work available for retry and preserve the last playable recording. Restore and migration mark legacy chapters with missing audio as pending.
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
