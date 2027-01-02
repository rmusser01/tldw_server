---
id: TASK-17976
title: Make POST /rag/batch honour include_media_ids, include_note_ids and collection_id
status: Done
labels:
- rag
- api
- bug
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
UnifiedBatchRequest does not declare include_media_ids, include_note_ids or collection_id, so Pydantic drops them silently and a batch the caller scoped searches the whole library. The single-request endpoint (/rag/search) honours all three and resolves collection_id through the caller's own collections database. Found while fixing TASK-17921.

ADR check: ADR required: no. Reason: this makes the batch endpoint match the existing single-request contract and adds no new rule.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A batch naming include_media_ids or include_note_ids returns only the named items, proven with an excluded document that matches the query
- [x] #2 collection_id limits a batch to the ready media of the caller's own collection, and an unknown collection answers 404 before any query runs
- [x] #3 Both lists empty or absent still means the whole library, and an empty list beside a named list of the other kind does not widen the search
- [x] #4 A resumed batch keeps the scope it was started with, and note IDs trigger the same permanent-deletion check as a notes source
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Cause: UnifiedBatchRequest did not declare the three fields, so Pydantic dropped them before the endpoint ran. The pipeline already honoured the ID lists.

Changes:
- UnifiedBatchRequest declares include_media_ids, include_note_ids and collection_id. The batch endpoint resolves the collection with the helper /rag/search uses, before the batch is admitted, so an unknown or foreign collection answers 404 and keeps the billing headers.
- A checkpoint stores the resolved media IDs, so a resumed batch keeps its items even if the collection grows. The permanent-deletion check on resume also covers batches that name notes only through include_note_ids.
- Review finding: a user_id in the body chose whose vector index and query-rewrite cache a batch used. The batch now binds the signed-in user, as /rag/search does.

Verification (2026-12-25, base 30d6f524e1b):
- test_rag_batch_source_scope.py: 14 tests over real SQLite media, notes and collections stores. On base 12 fail and the 2 whole-library controls pass; all 14 pass here.
- 134 affected test files: 2515 passed, 45 skipped, 20 failed. On base and branch, 18 of those 20 fail and 2 pass (they had timed out under load). Comparing messages found one addition of ours, endpoint patches above the ratchet ceiling; the tests now patch the home modules and that is gone.
- Ruff, mypy ratchet (with and without Pydantic), static lint suite, pre-commit and Bandit: no new findings. The privilege route registry is identical.
- Two independent Opus reviews. Every finding on this change is fixed.

Known and not changed here:
- An administrator who resumed an ownerless checkpoint that searches notes got a 500, because the deletion check asked about user "None". It now checks that administrator (found in the combined review).
- openapi.fingerprint.json stays as on dev, by the owner's decision for this PR. The schema has three new batch properties and new descriptions for /rag/batch and the ignored ID fields, so regenerate it on dev before the next release into main.
- The batch still ignores other UnifiedRAGRequest fields. workspace_id is the only other scope field: without it workspace artifacts stay excluded, so results are too narrow, not too wide. sql_target_id, fts_level, strategy, agentic_*, rag_profile, grading and claims fields are ignored too.
- numeric_fidelity_behavior=retry still searches outside the named media until TASK-17921 (PR 6038) lands.
- feedback_user_id in the body chose whose personalization data boosts scores, on all RAG routes. Fixed in the same PR by TASK-18020.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
POST /api/v1/rag/batch now searches only the media, notes or collection the request names, keeps that scope on resume, and retrieves as the signed-in user. Requests that name no sources behave as before.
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
