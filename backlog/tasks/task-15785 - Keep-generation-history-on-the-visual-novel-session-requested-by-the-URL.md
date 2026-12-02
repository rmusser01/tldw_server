---
id: TASK-15785
title: Keep generation history on the visual novel session requested by the URL
status: Done
labels:
- webui
- visual-novels
- reliability
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A generation inspector link for a missing session currently selects the first session in the user's directory and requests its history. The route also mounts before the Next router resolves its ID. Restore exact session selection and recovery while retaining the default choice and existing controls in the general workspace. Implements TASK-15723.112 from #3732.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A missing, malformed or still-unresolved route ID never displays or requests another session's history. The user can return to the session directory.
- [x] #2 A valid explicit session survives refresh, route changes and keyboard session selection. The ordinary workspace still selects the first available session.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Checked receiving dev 99bb66c1ae and 141 open PRs for the workspace, generation route and their tests. No open PR changes these files. The current workspace falls back to the first session in its initial list, and the route currently accepts any finite number. ADR assessment: retain the existing VN session API and Next routing contract. No new durable architecture rule is introduced.
Eleven route and workspace cases failed on dev before the fix. All 134 WebUI VN Play and VN Scripts cases then passed, along with all 49 FastAPI VN contract cases. The normal Chromium smoke run passed both journeys. The new journey used the shipping Next client and controlled responses for sessions 1 and 2. Session 9999 issued zero history requests, keyboard selection changed the address to session 2, reload retained it, Back returned to 9999, and the directory selected session 1. A malformed link offered a return to the directory without mounting an inspector. Scoped TypeScript and ESLint passed. The backend owner-scoped directory returns all live sessions; the existing API and schema are unchanged. Bandit has no Python implementation to analyze in this frontend-only diff.
Review and full local route verification are published in https://github.com/rmusser01/tldw_server/pull/3792 against dev.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Generation links select only the requested session, wait for router hydration and recover to the session list for missing or invalid IDs. Selecting or creating a different session from the inspector changes the URL. The general workspace keeps its first-session default.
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
