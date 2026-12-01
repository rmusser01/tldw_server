---
id: TASK-15888
title: Repair the PostgreSQL Web Clipper v55-to-v56 upgrade
status: Done
labels:
- bug
- postgres
- migration
references:
- https://github.com/rmusser01/tldw_server/issues/3001
- https://github.com/rmusser01/tldw_server/pull/3634
- Docs/ADR/036-web-clipper-external-identity-mapping.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Fix GitHub issue #3001 by accepting existing owner-scoped Web Clipper constraints during the v55-to-v56 PostgreSQL transition.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The PostgreSQL migration accepts both the legacy and the already owner-scoped schema.
- [x] #2 Owner-scoped identities and workspace mappings remain correct when users share a clip ID.
- [x] #3 The migration installs and validates the canonical constraints and preserves fail-closed data checks.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Existing ADR-036 governs owner-scoped Web Clipper identity and the transactional migration. The fix corrects historical schema recognition and normalization within that decision.
Restricted-role PostgreSQL reproduced the v56 constraint verification error on both empty and populated owner-scoped layouts. The migration verifies key shapes and referential actions, replaces recognized keys with canonical names, matches placements using the clip and source note, and uses the note owner for rekeying. It temporarily releases FORCE RLS for the verified table owner under the migration transaction and restores it before advancing the version.
Python 3.12 verification passed 37 migration and owner-isolation tests with PostgreSQL required and 46 schema structure and function-size checks. Scoped Ruff and Bandit passed. Independent review prompted exact foreign-key action checks and a regression for preserving a restrictive key.
Renumbered from TASK-15656, which dev uses for Quick Ingest source recovery. ADR-036 governs the migration requirement to verify exactly one root text id before rewriting Sync history.
Restricted PostgreSQL reproduced the duplicate root id bug before the fix. The migration now counts root ids in original JSON before normalization. The regression proves rollback and a successful repair retry that preserves nested keys. Replaced the fake hidden-reference test with a real forced-RLS foreign key; the prior test-quality increase no longer appears.
All 38 migration and tenancy cases passed with PostgreSQL required. A separate restricted-role startup and reopen succeeded from a v55 database seeded by historical application source, with a fixture-only correction for its fresh-install keywords index target. Scoped Ruff, syntax, Backlog unique IDs, and Bandit passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The PostgreSQL v56 step accepts the legacy and owner-scoped layouts and installs the verified canonical constraints. It preserves public clip IDs, reconciles the owner of each note and placement, and restores forced RLS before publishing the version. Real PostgreSQL tests cover both layouts, shared public IDs, canonical and legacy note IDs, restrictive custom keys, and rollback for a mismatched placement.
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
