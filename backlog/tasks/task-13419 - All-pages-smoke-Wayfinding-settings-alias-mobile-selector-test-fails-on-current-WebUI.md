---
id: TASK-13419
title: 'All-pages smoke: Wayfinding settings alias/mobile selector test fails on current
  WebUI'
status: Done
assignee: []
created_date: 2026-10-02 02:39
labels:
- webui
- testing
dependencies: []
references:
- apps/tldw-frontend/e2e/smoke/all-pages.spec.ts
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found while re-running the full e2e/smoke/all-pages.spec.ts for TASK-13414 (2026-10-01, backend MINIMAL_TEST_APP single_user, WebUI standalone build:dev bundle and next dev --webpack). 'Smoke Tests - Wayfinding > settings alias and mobile section selector keep route context clear' fails deterministically on all retries in both runtimes. Standalone bundle: after /settings/image-gen redirects to /settings/image-generation, /settings at 390x844 has no level-1 heading matching /setup & recovery/i within 30s. next dev: the /settings/image-gen 'This route has moved' page never reaches /settings/image-generation within 30s. The UX Smoke Gate does not run this describe (it greps 'Smoke Tests - All Pages'), so CI stays green while the full spec is red. Not an allowlist issue: no console or request noise is involved.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Root cause identified: test drift versus a real redirect or mobile-heading regression on /settings
- [x] #2 The Wayfinding settings alias test passes against the standalone bundle and next dev, or is updated to the current contract with a recorded reason
<!-- AC:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [x] #1 Acceptance criteria completed
- [x] #2 Tests or verification recorded
- [x] #3 Documentation updated when relevant
- [x] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [x] #5 Final summary added
- [x] #6 Known skips or blockers documented
<!-- DOD:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Chromium on dev 5dddf221ab05 followed /settings/image-gen to /settings/image-generation and saw one active desktop navigation item. At 390 × 844 the original assertion timed out. The accessibility snapshot showed Settings at level 1, Setup & Recovery at level 2, and a labeled Settings section combobox. The smoke test now asserts both headings, the selected /settings value and the hidden desktop preferences link.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The corrected Playwright case passed in Next development mode with webpack and on the packaged standalone bundle from 4c9802889c90. The route, redirect, navigation and heading components were identical on both revisions. Four focused Vitest cases passed, and ESLint reported no diagnostics in the changed smoke spec. The existing smoke fixtures were used in both browser runs. Only test coverage and this record changed. Bandit does not apply to these TypeScript and Markdown changes.
<!-- SECTION:FINAL_SUMMARY:END -->
