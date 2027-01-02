---
id: TASK-18020
title: Read and write RAG feedback only as the signed-in user
status: Done
labels:
- rag
- security
- tenant-isolation
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
POST /api/v1/rag/search, /search/stream and /batch accept feedback_user_id in the body and keep any explicit value. With apply_feedback_boost the pipeline opens that user's personalization store, so another user's priors change the caller's scores (which can reveal whether that user engaged with a media ID) and a missing user directory is created. POST /api/v1/rag/feedback/implicit resolves the body user_id ahead of the signed-in user, so a caller can write events into another user's store. Found while reviewing TASK-17976. No document text leaks.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Search, streaming search and batch score as if no feedback_user_id was sent when the body names another user, proven with real personalization stores
- [x] #2 Implicit feedback naming another user is saved in the signed-in user's store and leaves the other store unchanged
- [x] #3 The single_user alias still resolves to the signed-in user, and a resumed batch reads the checkpoint owner's feedback
- [x] #4 Naming a user in feedback_user_id, or in an implicit event, creates no directory for that user
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Cause: resolve_rag_request kept an explicit feedback_user_id even with a signed-in user, and /feedback/implicit passed the body user_id to the endpoint's own copy of that resolver. A batch body user_id reached the feedback store too, because feedback falls back to it.

ADR check: ADR required: no. This applies the existing rule that RAG routes run as the authenticated owner (TASK-15721.2556) to feedback; no new rule.

Contract: test_rag_retrieval_owner.py expected feedback_user_id="feedback-label" to be kept. It came with 8dd707e54f6 and 80640ae6b8d (PR 3734), which bound only the retrieval user_id. Neither the commits, TASK-15721.2556 nor the PR discussion give a reason to keep it, so the tests now expect the signed-in user.

Changes: resolve_rag_request ignores feedback_user_id when there is a signed-in user, which covers search, stream, batch and resume. A caller without a signed-in user may still name one. An ownerless checkpoint, which only an administrator can resume, uses that administrator's feedback. Removed the "Feedback user id" box, and after the combined review the equally ignored "User ID" box, from the search settings and the field from the /features list. At the owner's request (2026-12-26) the schema now describes feedback_user_id (search and batch) and the implicit-feedback user_id as ignored.

Verification (2026-12-25, base f452c68d1a1):
- test_rag_feedback_owner.py: real media and personalization stores behind the four routes. With the two app modules from dev its cases for another user's ID fail; all pass here.
- Full RAG and RAG_NEW suites plus every other affected test file (257 files). Four tests fail, on dev too, with the same causes: patch ratchet (14 other endpoint modules), stale privilege snapshot (the live registry is identical to dev's), expected-user route binding, provider import smoke (tldw_profile_core missing in the subprocess).
- Ruff, mypy ratchet (with and without Pydantic), static lint suite and Bandit: no new findings. Vitest for the changed UI files: 11 passed; the TypeScript check was not run.
- Independent Opus review: no important findings, 3 minor and 5 nits, all fixed; the re-review found nothing further.

Merge with dev on 2026-12-27: PR 4817 (TASK-15721.2020) landed first with its own fix for the same routes. Its shared resolve_rag_user_id replaces the resolver changes described above, and its schema descriptions are used, also for the batch request. This task keeps the resume rule for ownerless checkpoints, the remaining UI and /features clean-up, and test_rag_feedback_owner.py.

Verification after that merge (dev 27787a5d3c6): 284 affected test files, 4,918 passed. The failures (web fallback tokenizer download, expected-user route binding, provider import smoke, patch ratchet) are the same on that dev commit. Opus review of the merge: no critical or important findings. Its minor ones are fixed: batch and streaming search answer 401, not 500, for a signed-in user without a usable ID, and the Notes deletion check uses the same owner as retrieval.

Known and not changed here:
- A batch body user_id also picked whose vector index and directory retrieval uses. Fixed in the same PR by TASK-17976, so test_rag_feedback_owner.py::_batch no longer excuses errors.
- openapi.fingerprint.json stays as on dev, by the owner's decision for this PR. Regenerate it on dev before the next release into main.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
RAG search, streaming search, batch and implicit feedback now read and write personalization feedback only as the signed-in user, whatever ID the body names. Resumed batches use the checkpoint owner's feedback, and the single_user alias still works.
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
