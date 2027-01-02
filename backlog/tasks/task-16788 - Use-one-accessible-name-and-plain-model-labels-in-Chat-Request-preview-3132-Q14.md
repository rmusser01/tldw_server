---
id: TASK-16788
title: Use one accessible name and plain model labels in Chat Request preview (#3132
  Q14)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The Request preview heading differs from its spoken region name. Its details control and model still use composition and scope jargon outside the English catalogs. Align names and expose the full model label in narrow layouts.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Match the accessible region to Request preview and use plain show and hide labels.
- [x] #2 Display the selected model and provider without clipping, preserve collapsed behavior and align both English catalogs.
- [x] #3 Enforce the updated terminology in copy lint and verify the browser and component journeys.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuse the existing translated heading for the landmark and the existing model display formatter. Keep request content and provider selection unchanged.
Five preview checks and a copy fixture failed before the changes. cd apps/packages/ui; node_modules/.bin/vitest run PlaygroundCompositionPreview.test.tsx Playground.cockpit-controls.test.tsx Playground.cockpit-a11y.test.tsx PlaygroundContextRail.first-slice.test.tsx playground-composition-preview.test.ts passed 100 tests. Node copy tests 24 passed. Copy lint --all and origin/dev with --check-mirrors passed. Chromium checked the rendered panel with both client styles at 240, 320 and 399 px, all six passed. Shared lint 7036 files, strict tsc, 38-file ratchet and WebUI typecheck passed. Workflow ESLint 0 errors and 53 warnings. Both TASK-16787 live identity journeys passed with the isolated server. The broader five-test run passed two, two hit picker focus tracked by TASK-16789 and one could not find the server-advertised Ollama model. No Python changes for Bandit. Native speech pending.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Use the visible Request preview heading as its region name, wrap long model labels, and explain the details disclosure in plain language. Guard the copy and test both states.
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
