---
id: TASK-15772
title: Recover unsaved document reading positions across page exit
status: Done
labels:
- webui
- document-workspace
- persistence
references:
- TASK-15723.213
- TASK-13950.49
- apps/packages/ui/src/hooks/document-workspace/pending-reading-progress.ts
- apps/packages/ui/src/hooks/document-workspace/__tests__/reading-progress-exit.test.tsx
- apps/packages/ui/src/hooks/document-workspace/__tests__/useAnnotationSync.test.tsx
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-15723.213 found unsaved reading positions and annotations could be lost on exit. The authenticated annotation unload and replay changes already cover much of this path. Finish the remaining exit and recovery cases in the shipping reader.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Beforeunload, pagehide and in-app exit preserve the latest eligible position for the verified owner and document. Failed or incomplete saves stay eligible for replay and cannot overwrite newer progress.
- [x] #2 Reopening uses the canonical authenticated progress PUT and restores the latest position across API key and JWT, separate and quickstart origins. Cover oversized annotation delivery, cold reads and owner changes.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Verify the existing annotation and speech repairs separately. Use the verified connection and existing document save contract. No new public API or durable architecture decision is proposed.
Origin/dev 99bb66c1ae includes the authenticated annotation keepalive/replay from 5af97db2f9 and scoped normal progress and annotation acknowledgements from e1294bdc27. Original red/green tests found no durable position on either exit event, lost pending updates before annotation header preparation, first-page resets on a same-tab URL synchronization, and a stale cached page on a same-session reopen. Pending recovery page 5 and subsequent page 9 completed in the order [9,5] before sharing the serialized writer. Existing TASK-13950.49 covers broader annotation queue maintenance.
On exit, synchronously record eligible page/zoom/view/CFI changes under verified authority and document. Reopen restores the queued position and replays it with the existing authenticated PUT. Ordinary saves, recovery and later edits share ordered per-document requests, and only a matching canonical response clears the submitted snapshot. Current-tab URL reconciliation preserves the live viewer. Annotation checkpoints cover pagehide, beforeunload and route cleanup even before transport headers are available. The existing API, annotation storage and authentication conventions apply; no new ADR or user-facing documentation is required.
Frozen Vitest 4.0.18/jsdom 28.1: 583/583 across 37 Document Workspace/store/transport suites, including 11 new reading-position regressions and two new annotation checkpoints. Coverage includes delayed initial reads, unchanged tabs, same-cache reopen, offline verified scope, held/rejected/incomplete writes, owner isolation, 64 KB EPUB CFI and large annotations. A four-case real-client matrix verified progress PUT with API key and JWT under quickstart-relative and advanced separate-server transport. Production annotation tests cover API-key, JWT, cookie CSRF and bounded keepalive/oversized replay. Native Chromium opened the SQLite-backed three-page PDF, moved to page 3, navigated away before debounce, reopened after injected 405 with the warning and page 3 intact, and then confirmed live authenticated persistence to SQLite and an empty local journal. Scoped TypeScript passed. ESLint reported the same nine pre-existing store warnings and no errors. Backend persistence, annotation sanitization, actor and replay suites: 17 passed and three Postgres cases skipped by the fixture because Postgres was unreachable. Bandit scanned the touched TypeScript scope, with no Python implementation to analyze.
Submitted to dev in PR #3782 (https://github.com/rmusser01/tldw_server/pull/3782). The independent narration ownership fix is PR #3781.
Follow-up verification on the published reader head used the same local PostgreSQL 18 service as the organization audit. All 33 annotation replay, synchronization, sanitization and expected-actor cases passed across SQLite and PostgreSQL, including all previously skipped PostgreSQL cases. The initial disconnected-fixture result above remains as history.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Checkpoint unsaved reading positions and annotations when the reader leaves. Restore the verified owner’s queued page, zoom, view mode or EPUB location and replay it through the authenticated progress API. Preserve a newer position when an old write completes, including across a quick in-app reopen.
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
