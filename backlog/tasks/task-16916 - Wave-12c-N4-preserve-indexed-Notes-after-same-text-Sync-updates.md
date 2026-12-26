---
id: TASK-16916
title: 'Wave 12c N4: preserve indexed Notes after same-text Sync updates'
status: Done
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Track semantic versions when Sync advances a note revision without changing its text. See Docs/Development/2026-11-12-ux-burndown/wave12b-12c-scope.md, 12c-D N4.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 An unchanged-text Sync revision preserves indexed chunks and advances their version without new embedding work
- [x] #2 Changed text and pending notes still request indexing in the envelope dataset
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. ADR-031 and the existing local semantic-version rule apply without new storage, wire or provider contracts. Plan: reproduce using fixture-only Sync pushes, apply the existing note-store helper, then verify lifecycle and rollback.
Baseline two Sync semantic lifecycle cases passed on dev f5aac36cda3. Reuse the semantic version advance integration fixture (stored manifest, no provider) to verify indexed, replay, changed text and rollback behavior on both database backends.
RED: same-text Sync preserved version 1 instead of following note version 2, in indexed and pending states and inside a transaction before rollback. GREEN: python -m pytest tldw_Server_API/tests/Notes_Graph/integration/test_semantic_version_advance.py tldw_Server_API/tests/Sync/test_sync_v2_notes_semantic_lifecycle.py tldw_Server_API/tests/Notes_Graph/integration/test_semantic_note_lifecycle.py tldw_Server_API/tests/Notes_Graph/unit/test_semantic_content.py passed 32, no skips. Official pg_database_config and SQLite, synthetic manifests, no provider. Replay unchanged, text edits still enqueue and rollback restores note and manifest. Ruff 3 files clean; mypy production diff no new findings; compileall and Backlog ID check passed. Bandit exit 1: 80 test assertions, two inherited B608 and one inherited test B106 identical to baseline, no scanner errors. No new schema, API or configuration; no separate user docs needed. Independent N4 only, not the other 12c writers or migration.
Renumbered the unpublished Notes task because PR #5904 took TASK-16912. Only the tracking record changed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Preserve search eligibility on version-only Sync note updates by applying the existing version advance helper inside the note transaction. Pending records follow the new version, and same-version replay leaves the index alone.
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
