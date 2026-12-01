---
id: TASK-15778
title: Open the selected Inspector record from legacy and collection links
status: Done
labels:
- webui
- media
- navigation
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The /media/[id]/view alias currently replaces every item URL with the bare media workspace. Collection row actions use that alias. Route the known ID directly to the canonical inspector permalink and wait for the Next route parameter on old bookmarks.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A collection row and a direct legacy URL open the requested record even when it is absent from page one. Reload and back preserve the intended selection and history behavior.
- [x] #2 During hydration no bare-workspace replacement occurs. Missing or invalid IDs fall back once. Test the actual redirect and visible inspected record.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Confirmed on dev 99bb66c1ae and on the current Media Inspector branch. The inspector already hydrates an off-page canonical ?id= permalink. Preserve shared WebUI and extension behavior, the existing redirect recovery panel and history replacement. No new ADR is required.
On dev 99bb66c1ae the mounted legacy page replaced its unresolved item with /media. The repaired page waits for Next routing, canonicalizes a positive decimal ID without rounding and uses the existing Inspector permalink builder. Collection rows use that same link directly. Two native Playwright workflows drove the real Next app with controlled HTTP. With item 123 absent from the first page, the detail GET completed and its title was visible after direct navigation, reload and opening collection 7. Back returned to that collection. All 94 navigation tests and 40 related Inspector/collection tests passed. After the final test-table cleanup all 12 redirect component cases passed. Scoped WebUI TypeScript passed. The local Next development server needed a warm client build for browser verification. Production changes are TypeScript only. The current permalink contract already exists and needs no ADR change. Review link: https://github.com/rmusser01/tldw_server/pull/3772.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Legacy bookmarks and collection rows open the requested Media Inspector record, including records beyond the first result page. Hydration no longer removes the ID, invalid IDs recover to the library, and reload and browser history preserve the intended destination.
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
