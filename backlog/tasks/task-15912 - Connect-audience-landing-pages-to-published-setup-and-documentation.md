---
id: TASK-15912
title: Connect audience landing pages to published setup and documentation
status: Done
labels:
- webui
- navigation
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
New visitors following the self-hosting and documentation controls on the three audience pages reach missing local paths. Restore the published installation and project destinations and keep the Researchers console handoff.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use a keyboard or pointer from all three audience pages to reach the installation guide and the intended documentation or project source.
- [x] #2 Verify the shared header and footer links, the on-page feature destination, reload and the existing Researchers console handoff.
- [x] #3 A signed-out visitor can open each of the three documented public pages before connecting to a server. Private routes retain their existing shell and sign-in behavior.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Source finding TASK-15723.7. ADR assessment found no change to routing architecture. The pages already use ordinary links to public documentation and the existing research console. Plan: reproduce the broken actions on the mounted pages, repair their destinations, then check keyboard and pointer navigation in Chromium and verify the published pages.
On unmodified dev, all six mounted route checks failed with the expected local destinations or stale source link. The existing Researchers handoff passed. An exact-path search across 144 open pull requests found no competing edit. The published documentation and its Getting Started (Self-Hosting Profiles) page returned HTTP 200 with their expected headings.
A clean Chromium context exposed an earlier blocker on the actual route: the public pages had to pass the account and server-readiness shell before rendering their installation links. The published WebUI guide describes the three exact /for routes as public. Check these pages before bootstrap with the existing app-layout fixture and retain private-route controls.
Six link tests and three signed-out app-shell tests failed on dev. Server rendering exposed a title split across React text nodes; its regression test also failed before the single-string title change. All 183 navigation, layout and audience tests across 20 files now pass, including the existing sign-in checks and an unlisted /for route. The full WebUI typecheck and scoped ESLint passed. This TypeScript-only fix has no Python Bandit scope.
Three real Chromium journeys began in a fresh signed-out context with no backend listening. On a 390px Researchers page, a 1280px Journalists page and a 390px OSINT page, Enter opened Getting Started (Self-Hosting Profiles), refresh returned HTTP 200, Back restored the audience page, the secondary pointer action opened the live docs or the server repository, and the footer scrolled the Features heading into view. The published docs and installation pages and the main-branch contributing guide were checked independently.
The code and verification are published for dev review at https://github.com/rmusser01/tldw_server/pull/3796.
PR #3796 was originally filed as TASK-15788. Renumbered to TASK-15912 during integration because dev already uses TASK-15788 for a separate merge-queue CI task.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Public audience pages render their static content while the application is unconfigured. Their installation and documentation actions use the published guides, OSINT opens the server repository, and the footer links to the current feature section and contributing guide. The unimplemented pricing destination was removed. The existing Researchers handoff still opens /research.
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
