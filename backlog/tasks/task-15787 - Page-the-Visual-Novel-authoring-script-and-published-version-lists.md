---
id: TASK-15787
title: Page the Visual Novel authoring script and published version lists
status: Done
labels:
- webui
- visual-novels
- bug
references:
- https://github.com/rmusser01/tldw_server/pull/3794
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The /vn-scripts workbench discards next_offset from both the selected author’s 25-script list and each 50-item published version list. A later page must be reachable without replacing the selected script or discarding an unsaved draft.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Reach script 26 via the returned continuation, preserve the open draft while browsing, select that script and load its own editor.
- [x] #2 Reach the 51st version, retain previous versions and unsaved text on failure and retry, and prevent duplicates or extra fetches after the final page.
- [x] #3 A selection change or publish refresh invalidates any older version read, including an A-to-B-to-A selection, without mixing version rows, errors or pending controls.
- [x] #4 Existing initial, empty, single-page, template creation, and publish flows remain functional; verify the paginated API shape and the mounted workbench.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Historical audit TASK-15723.120 at 6fb5d1cb. Current dev 99bb66c1ae still discards pagination in VNScriptsWorkbench.tsx; listVNScripts and listVNScriptVersions already accept offsets and the authenticated endpoints return next_offset. Checked 141 open PRs and complete file lists for 14 large PRs; no competing script workbench changes. The asset monitor is a separate upstream disposition for .119. ADR required: no. This uses the existing owner-scoped offset API, current workbench layout and native buttons. Plan: capture failing mounted script and version flows, retain server cursors and request ownership, then exercise retry, stale completion and native navigation.
Five mounted regressions failed before implementation because the script and version page controls were absent. A separate delayed template version failure erased a newer published first page and was reproduced before guarding its completion. All 64 script workbench and API-client tests passed, including seven new cases and a single-page compatibility assertion. Full VN Scripts API coverage plus the SQLite scale fixture passed 41/41. The latter created 26 scripts, saved and published 51 revisions, verified distinct owner-scoped reads across offsets 25 and 50, and verified the alternate owner has no scripts or access to these versions. Native Chromium replayed those HTTP responses through the real Next.js /vn-scripts route, retried a 503 with Space, and opened the last script using Enter. Initial Strict Mode script reads were 0,0; one continuation read used offset 25. Version offsets were 0,50,50 for the first script and 0 for the selected last script. Scoped TypeScript and ESLint passed. The canonical task format suite passed 4/4. Bandit scanned the touched directories; all three production/test files are TypeScript and it found no Python input.
Published implementation 57975b42320d10b391fd038894e92b1698985057 in PR #3794 against dev. The review includes the frontend, SQLite, and Chromium verification results.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The Visual Novel authoring workbench exposes bounded continuation controls for scripts and published versions. Paging preserves the current selection, unsaved JSON and previous pages. Failed continuation requests retry the same offset. Repeated rows have one control per ID, and a replaced selection or publication prevents older page responses and errors from changing the current versions. The public API already provided both continuations.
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
