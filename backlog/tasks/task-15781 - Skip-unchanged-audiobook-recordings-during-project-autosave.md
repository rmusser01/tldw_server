---
id: TASK-15781
title: Skip unchanged audiobook recordings during project autosave
status: Done
labels:
- webui
- audiobooks
- indexeddb
references:
- TASK-15723.117
- TASK-15727
- apps/packages/ui/src/hooks/useAudiobookProjects.ts
- apps/packages/ui/src/db/dexie/audiobook-projects.ts
- apps/tldw-frontend/__tests__/audiobook-project-persistence.test.tsx
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Continuing TASK-15723.117 on PR 3739. The atomic save already preserves asset IDs and net capacity but still rewrites each unchanged recording on metadata edits. A real public save/load/save through Dexie rewrote all three recordings on a title-only change.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 After loading a three-chapter book, a metadata-only public-hook save performs zero audio writes and zero full-catalog scans, preserves original asset IDs, and reloads playable recordings.
- [x] #2 Replacing one recording writes exactly one audio row, including an equal-size replacement. Repeated saves, larger projects, cold legacy loads, failed writes and concurrent metadata saves retain the correct recordings and quota behavior.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Base abb3b6e99d on PR 3739. A hydrated three-chapter project rewrote three audio rows on a title-only save. The prior atomic quota fix already preserved their IDs and avoided global scans in this case. Compared the complete file census and 133 current open PR heads. The current studio project remembers immutable Blob identities after load or successful atomic save. Verify durable keys without materializing unchanged recordings, fetch only candidate replacements or unverified legacy references, and recover missing assets from loaded audio. ADR-008 applies to the existing IndexedDB storage policy; schema, capacity limits and public behavior are preserved without a new ADR.
Sixteen real Dexie storage tests and three migration tests passed, including the 3- and 64-chapter counted cases, equal-size replacement, repeated save, independent concurrent writer, disappeared asset, undefined/null legacy reference maps, full capacity and transaction rollback/retry. Eight existing mocked StudioPage tests passed with a scoped 20-second runner timeout. The dense status fixture timed out at five seconds on unchanged dev and the candidate under system load; no repository timeouts changed. Native Chromium cold-reloaded the 64-chapter book using real IndexedDB. Editing the title produced zero audio writes/body queries, one equal-length replacement wrote once, all asset IDs persisted, and the browser decoded and played the original and replacement WAV files to completion. Scoped TypeScript/ESLint, git diff --check, canonical task and ID checks passed. Bandit has no Python to analyze in the touched TypeScript scope. No user-facing documentation change was needed.
Reviewed together with the atomic quota correction in https://github.com/rmusser01/tldw_server/pull/3739.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Audiobook metadata saves now keep existing recording IDs and avoid fetching or rewriting their audio bodies. A regenerated recording writes only that chapter; another writer’s recording, older projects and quota rollback keep their existing behavior.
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
