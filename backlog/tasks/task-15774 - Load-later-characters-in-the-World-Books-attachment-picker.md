---
id: TASK-15774
title: Load later characters in the World Books attachment picker
status: Done
labels:
- webui
- world-books
- bug
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The World Books attachment tools use the default 100-character endpoint page. Character 101 and later cannot be selected for attachment or removal. Use the existing paginated character service, retain the deferred relationship-loading boundary and prevent abandoned reads from starting subsequent requests.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 From the shipped manager on desktop and mobile, attach and detach character 101 and preserve the existing desktop matrix/list threshold.
- [x] #2 Unopened attachment tools make zero character or relationship calls. Small lists finish in a single catalog request and a true multi-page list honors the documented offsets and limits.
- [x] #3 Stop a canceled character page or relationship traversal without publishing incomplete data or continuing to request the next character. Preserve unavailable-character and disabled-link behavior.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Reproducing TASK-15723.225 from #3732 on dev 99bb66c1ae. Of 127 open PRs, #3269 alone touches WorldBooks/Manager.tsx and its head 81b0bb58 still calls listCharacters() at line 169. TASK-13260.213 addressed deferred association metadata and disabled links, not character catalog pagination. ADR required: no. Existing character endpoint and established all-character loader already support this read. Plan: write the shipped-manager and service regressions first, wire the existing service and cancellation, then verify responsive attach/detach and adjacent suites.
The shipped manager passes the TanStack Query cancellation signal to the existing all-character loader and per-character relationship transport. New mounted tests first failed on the first 100 rows and on continued reads after unmount. Final results: focused UI/service 99/99, complete World Books 240/240 (65 files), backend permission cases 9/9, and native Chromium /world-books 2/2 (1280px and 390px). Each width made zero unopened requests, issued one limit=1000 offset=0 request for 101 characters, and attached and detached character ID 101. The real service suite crosses 2,305 characters at offsets 0, 1000 and 2000. Scoped TypeScript passed, ESLint reported zero errors, and Bandit found no Python files in the changed frontend scope. Release-route responses were controlled at the HTTP boundary.
Submitted to dev as PR #3780 (https://github.com/rmusser01/tldw_server/pull/3780). Both browser sizes exercised attach and detach with controlled HTTP, and the backend permission checks ran separately.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The attachment picker now uses the established paginated character catalog and stops abandoned catalog or association reads. Tests verify later IDs, cancellation, disabled links, selection and mutation IDs across the desktop matrix/list and mobile presentations. The existing character loader retains its 20-page safety bound, and associations remain lazy and serial. The HTTP contract and user documentation are unchanged.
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
