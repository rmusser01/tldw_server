---
id: TASK-15803
title: Ship the extension guides in the WebUI documentation viewer
status: Done
labels:
- webui
- documentation
- packaging
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The extension tab lists a generated README even though the repository ships a viewer guide and a Markdown guide. The WebUI server, standalone tracer and Docker build use a missing directory. Follow-up to audit TASK-15723.4.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The checkout and standalone documentation APIs list and read both tracked extension guides, and published server guides remain available.
- [x] #2 The extension tab renders each real guide on refresh, and a genuinely empty installation still shows a useful source hint.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Read 161 open PRs and found no current owner for the documentation helper or its tests. Repair the documented existing filesystem lookup and packaged source paths. No new architecture decision is required.
Three of 13 documentation library tests failed before the correction. All 13 passed with both repository guides, published server docs, an empty extension directory and an isolated standalone fixture. Six shared UI and template guard checks passed, including both real Vite-bundled guides and the explicit empty-host fallback. ESLint and git diff --check passed. Markdown, TypeScript and Next/Docker packaging only, so no Python scope for Bandit. The README documents the actual bundle paths.
Built the actual Next standalone App, Document, documentation page and API routes. The manifest and content trace each included both extension files, byte-identical to the tracked originals. Chromium read both topics through the packaged APIs, activated the second guide by keyboard and repeated both selections after reload. The native run also verified that a wrong file extension returns 400 and a POST to the manifest returns 405. The server guide count remained above 100.
Published against dev in https://github.com/rmusser01/tldw_server/pull/3813. The full WebUI tsc --noEmit --incremental false and all repository hooks passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The WebUI API, standalone build, Docker image and source labels use the two shipped extension guides. The extension still discovers its bundled Markdown and a genuinely empty installation shows the expected directory. Both guides rendered from the packaged Next server.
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
