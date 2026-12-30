---
id: TASK-17917
title: Remediate retro Important findings for Notes Graph normalization (#5176)
status: Done
labels:
- retro-review
- bugfix
references:
- tldw_Server_API/app/api/v1/endpoints/notes_graph.py
- tldw_Server_API/app/core/Notes_Graph/graph_service.py
- tldw_Server_API/tests/Notes_Graph/unit/test_graph_filter_normalization.py
- apps/packages/api-types/openapi.fingerprint.json
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remediate live retroactive code-review Important findings from PR #5176 in notes_graph.py and graph_service.py. ADR required: no (bug fixes and route query-binding alignment within existing Notes Graph architecture).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Convert get_note_neighbors to Annotated[NoteGraphRequest, Query()] and unify _NotesGraphRoute RequestValidationError handling
- [x] #2 Normalize lowercase 'z' and padded timestamps in NoteGraphService._stored_utc and normalize created_at for GraphNode/list_orphans
- [x] #3 Add regression tests for /neighbors OpenAPI/query validation, lowercase 'z'/whitespace timestamps, and unreadable legacy created_at
- [x] #4 Targeted pytest, ruff, mypy, Bandit, static_lint_suite, suppression guard, and pre-push review pass
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Verified: pytest unit 109/109 passed; targeted integration test_graph_endpoint.py 26/26 passed; test_openapi_contract_artifacts.py 26/26 passed; ruff 3 files 0 new; mypy 2 files 0 new; Bandit 0 HIGH/MEDIUM; static_lint_suite.py 117/117 passed; suppression guard passed; 0 ratchet hits.
Pre-push review (af7fbb9b) caught Important #1 (positional call in test_notes_graph_permissions_claims.py) and Minor #1 (unit test coverage for list_orphans and _apply_time_range naive bounds); fixed and re-verified 127/127 passed, ruff 4 files 0 new, suppression guard passed.
Code review follow-up: regenerated apps/packages/api-types/openapi.fingerprint.json for GET /api/v1/notes/{note_id}/neighbors query-parameter contract change (export_openapi_schema.py --check and --check-paths passed), fixed ruff I001 import spacing in test_graph_filter_normalization.py, and added all touched references. Re-verified: 58 passed, guard=0, ruff=4/0, TQT=None.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Remediated PR #5176 retro Important findings: switched get_note_neighbors to Annotated[NoteGraphRequest, Query()] with unified _NotesGraphRoute RequestValidationError handling, normalized lowercase z/whitespace in _stored_utc plus created_at in GraphNode/list_orphans and _apply_time_range bounds via as_utc, and added regression tests. ADR required: no.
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
