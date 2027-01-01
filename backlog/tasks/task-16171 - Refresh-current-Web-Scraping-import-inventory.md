---
id: TASK-16171
title: Refresh current Web Scraping import inventory
status: Done
labels:
- web-scraping
- inventory
dependencies:
- TASK-15984
references:
- Docs/Design/WebScraping_Refactor_Import_Inventory.md
- Docs/Design/web_scraping_refactor_import_inventory.json
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Regenerate the checked-in JSON and Markdown inventory from current dev. The Phase 7 audit found five missing test imports and thirteen shifted lines. Keep the generator, tests, runtime imports, and is_content_page unchanged.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The standard generator reproduces both inventory artifacts exactly and the inventory suite passes.
- [x] #2 The change contains only the generated artifacts and this tracking record.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Based on dev abf356d739 and the Phase 7 read-only audit. No ADR is required for a generated-artifact refresh; no architecture or runtime behavior changes.
Official generator refresh: 325 records, five test imports added, thirteen line references updated, and no removals. All 12 tests in test_refactor_import_inventory.py passed. The first run exposed a missing fsrs==6.3.3 dependency in the existing venv; the successful rerun used the declared version in a temporary PYTHONPATH only. No repository dependency, generator, application, or test file changes. Backlog ID, canonical format and whitespace checks passed. Bandit not applicable because no Python files changed.
Rebased onto dev bb6ffbec43. The official generator reproduced both artifacts without further changes. Renumbered before publication because another open PR already uses TASK-16169.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Refreshed the JSON and Markdown Web Scraping import inventories without changing runtime behavior or moving is_content_page.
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
