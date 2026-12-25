---
id: TASK-45.44.9.14
title: Migrate GenerateTab feedback alerts to the design system
status: Done
labels:
- design-system
- webui
- product-state
- quiz
references:
- TASK-45.44.9
- https://github.com/rmusser01/tldw_server/issues/1666
- apps/packages/ui/src/components/Quiz/tabs/GenerateTab.tsx
- apps/packages/ui/scripts/design-system-product-state-baseline.json
- Docs/Design/tldw_web_design_system_component_examples.md
- https://github.com/rmusser01/tldw_server/pull/4394
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Deliver the GenerateTab follow-up identified in #1666. Replace only the Quiz GenerateTab feedback Alerts, retaining existing source selection, messages, and actions, and remove only verified-stale baseline entries for this file.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use the shared Alert for existing GenerateTab feedback without changing request, selection, or navigation behavior.
- [x] #2 Tests verify the alert roles and content and show that all four source retry actions still reload the correct data.
- [x] #3 Remove only the five verified stale GenerateTab baseline entries; no new guard findings or exceptions.
- [x] #4 Record focused tests, before and after verifier results, lint, TypeScript, and Bandit applicability.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Stage 1 (audit): Done. At dev 6a5472bbe4, the full guard reports eight live unbaselined Alert findings, zero active exceptions, and five stale GenerateTab rows. A ninth Alert uses a computed severity and will migrate with the others. No overlapping open PR found. Stage 2: add focused failing assertions and migrate the tab and stale rows. Stage 3: verify, review, commit, and publish against dev; update #1666 with before/after evidence. ADR required: no. This adopts the existing design-system contract/Alert API; no architectural policy, library, or CI changes.
Stage 2: Done. Fifteen new or strengthened regression cases reproduced the missing shared Alert marker before the migration. All nine Alert branches now use the shared primitive. Preserved translated text, test IDs where present, error details, retry requests and the Media Library link. Informational and success notices use the shared polite status role; warnings and errors use the shared alert role.
Stage 3 local verification: Done. 128 focused tests in seven files passed. GenerateTab guard: 8 unbaselined / 0 active / 5 stale to 0 / 0 / 0. Flashcards, Quiz, and StudySuggestions: 25 / 1 / 11 to 17 / 1 / 6. Full guard: 76 / 22 / 27 to 68 / 22 / 22, still exits 1 on pre-existing out-of-slice findings; verified that every other finding is unchanged. ESLint has 0 errors and no new warnings; UI typecheck output exactly matches the 12 unrelated dev diagnostics. Bandit is inapplicable to this TypeScript, JSON, and Markdown scope. No full browser run. No new ADR required. Public issue #1666 stays open for remaining tabs.
Stage 3 publication: draft PR #4394 opened against dev. GitHub #1666 and epic #1655 track the slice separately from merged burn-down counts.
PR #4394 review follow-up: restored the legacy AntD alert role on the source-review summary, no-media guidance, and generated study-materials summary. This supersedes the earlier default-status choice: these notices mount with their message, so a new polite live region may not announce it. Visual variants, labels, actions, and shared Alert defaults are unchanged. Three red role checks reproduced the difference; all 128 tests passed after the fix. Full guard and package TypeScript outputs match their previous baselines; no new ESLint diagnostics. No Python scope for Bandit and no manual screen-reader run. No new ADR.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Migrated all nine GenerateTab callouts to design-system Alert, preserving the original alert announcement role, copy, links, and retry behavior. Removed only five verified stale rows and cleared all eight live GenerateTab findings. All 128 focused tests passed. Unrelated guard, lint, and TypeScript debt is unchanged. Public delivery is tracked in PR #4394 and issue #1666.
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
