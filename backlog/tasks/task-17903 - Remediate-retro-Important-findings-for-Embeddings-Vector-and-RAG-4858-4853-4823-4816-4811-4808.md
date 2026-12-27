---
id: TASK-17903
title: 'Remediate retro Important findings for Embeddings, Vector, and RAG (#4858
  #4853 #4823 #4816 #4811 #4808)'
status: Done
labels:
- retro-fix
- embeddings
- rag
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remediate 8 Important retroactive code-review findings across PRs #4858, #4853, #4823, #4816, #4811, and #4808. ADR required: no (bugfixes and safety hardening within existing Embeddings/RAG boundaries).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 ChromaDB open_existing_for_update allows large/legacy writable stores without read-only preflight ceilings/WAL rejection and vector_compactor._sanitize_media_db_path avoids provisioning missing owner dirs (#4858)
- [x] #2 RAG downstream score merging/boosting handles unbounded inner-product scores without demoting >1.0 or dropping negative scores (#4853)
- [x] #3 RAG analytics_system avoids emitting duplicate analytics events on personalization save failure and maps invalid user_id ValueError to HTTP 400 instead of 503 (#4823)
- [x] #4 media_embeddings._store_collection_item holds manager.storage_access() across store_in_chroma + get + delete (#4816)
- [x] #5 Embeddings jobs_worker uses deterministic SHA-256 content digest for _chunk_checkpoint instead of random uuid4().hex (#4811)
- [x] #6 Embeddings jobs_adapter and Jobs manager filter desired=failed/processing by SQL status IN clause instead of full history scan (#4808)
- [x] #7 Targeted tests, ruff/mypy ratchets, suppression guard, and full bandit -q pass with zero new findings
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Remediated all 8 Important retroactive findings across PRs #4858, #4853, #4823, #4816, #4811, and #4808: updated ChromaDBManager.open_existing_for_update to validate dir/file non-symlinks without read-only preflight ceilings or WAL rejection and switched vector_compactor._sanitize_media_db_path to non-creating resolve_user_base_directory(); fixed RAG HYDE merge and numeric/table boost to handle unbounded >1.0 and negative inner-product scores monotonically; stopped UnifiedFeedbackSystem.record_implicit_interaction from emitting analytics before persistence succeeds and propagated invalid user_id ValueError for HTTP 400; wrapped media_embeddings._store_collection_item in manager.storage_access(); switched Embeddings jobs_worker _chunk_checkpoint to deterministic SHA-256 content digest; added multi-status SQL IN filtering in JobManager.list_jobs and EmbeddingsJobsAdapter for desired=failed/processing. ADR required: no. Verified: 38/38 tests pass, ruff & mypy ratchets 0 new findings, suppression guard PASS, full bandit -q 0 findings, EOF PASS.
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
