---
id: TASK-16204
title: Give the graph a sensible default focus
status: Done
labels:
- ui
- notes
- ux
references:
- Docs/Design/2026-12-11-notes-ux-review-round2.md
- backlog/tasks/task-16200 - Notes-round-2-remaining-backlog-P2-P3.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
R2-LNK-04 (P2, M). At 600 notes the Graph opens on a single node, "All notes" is capped at 500, and the toolbar wraps to 3 rows. Fix: default to the most-linked neighbourhood; collapse the toolbar.

ADR check: none expected.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Graph opens on the most-linked neighbourhood, not a single node
- [x] #2 The graph toolbar fits one row at 1024 px
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
- Backend: `GET /api/v1/notes/graph/hub` returns `{"note_id": ...}`, the live note with the most live note relationships. It counts manual links and projected [[links]] in either direction, only where the other end is live; ties go to the lowest id. It returns null when nothing is linked or the projection is rebuilding.
  - Store: `NoteGraphProjectionStore.most_linked_note_id`, with SQLite and Postgres owner clauses mirroring `list_orphan_note_ids`.
  - Permissions: same as `/graph/orphans` (`notes.graph.read`, rate limit, token scope).
- Frontend: with no note open in Graph view, the page asks for the hub and waits for the answer before focusing, so it does not centre on a fallback first. Fallback order: open note → most-linked → most recent → first listed.
- Toolbar: the filters (Tag, Linked only, Unlinked only) moved behind a "Filters" button, which shows how many are on ("Filters, 1 on") and says so in its name. The open/close behaviour of Graph settings was extracted into `NotesGraphToolbarPopover`, which both buttons now use. The over-cap hint now reads "Pick a tag under Filters…".
- AC #2 not met as written. The toolbar needs about 1,765 px against 564 px available at 1024, so one row would mean dropping most labels. What shipped: toolbar 233 → 165 px at 1024 and 181 → 113 px at 1440; canvas top 392 → 340 and 324 → 256.
- Tests:
  - pytest: 2 hub tests (manual links + trash; [[links]]) and 1 Postgres test (owner isolation). `test_notes_graph_edges.py` 11/11; projection-store unit 9/9; the Postgres file 2/2.
  - Vitest: 2 page tests (hub focus; fallback) and 1 Filters test. 4 filter interactions updated to open Filters first. 24 graph files, 289 tests.
- Bandit on the 3 touched Python files: 0 issues.
- Live (`p25-before` → `p25-after`; `p25b` in the dark theme): Graph with no note open went from 1 node / 0 links to 28 nodes / 39 links.
- Seen, not changed: the Tag select clips "All tags" at its bottom edge (already present before this change).
PR #4728 review supersedes the earlier toolbar limitation. The 1024px regression measured 232px before the change and now passes the single-row maximum of 64px, with controls accessible by keyboard and Escape returning focus. Chrome passed all four graph journeys including 320px and 720px layouts, 200% zoom, exact error codes, offline canvas and three-tab navigation. Offline list fallback avoids fetching an unavailable chunk. Seven NotesListPanel cases passed in isolation. Graph hub ownership and worker checkout cases passed on PostgreSQL. Regenerated and checked the OpenAPI artifacts. No new ADR needed under ADR-142.
Verified all 46 semantic endpoint, hub checkout, graph status and graph edge tests together. The semantic test client now supplies its existing owner to the request-user dependency so the router admission check runs. Ruff clean. Bandit added only test assertions.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Graph opens around the most-linked note. At 1024px the toolbar keeps navigation, search and views in a single row. Graph controls reveals the remaining actions. Cached graph access survives a lost connection.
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
