---
id: TASK-17910
title: 'Remediate retro Important findings for Writing, Chat Docs, Agent Orchestration,
  Webhooks, RAG Cache/Adapters, Claims Rebuild, and Crossref (#5466 #5460 #5458 #4988
  #4974 #4960 #4958)'
status: Done
labels:
- retro-review
- bug
- rag
- claims
- evaluations
- writing
- chat
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Domain-batched remediation of live Important findings from retroactive /requesting-code-review across PRs #5466, #5460, #5458, #4988, #4974, #4960, and #4958. ADR required: no — targeted bugfixes, fencing, error handling, and ratchet compliance within existing module architectures.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 PR #5466: writing_manuscripts passes credentials/resolver context to is_model_known_for_provider so unknown cloud models fail prevalidation
- [x] #2 PR #5460: remove chat_documents endpoint monkeypatch ratchet excess in test_document_store_backends and stop swallowing DB/runtime exceptions in DocumentGeneratorService.cancel_job
- [x] #3 PR #5458: keep dispatch_run under function_size_ratchet ceiling and pass run.session_id on failed dispatch cleanup
- [x] #4 PR #4988: webhook_transport strict cert-pinning honors WORKFLOWS_WEBHOOK_ALLOWLIST without DNS re-resolution, catches httpx.InvalidURL, and classifies wrapped ssl.SSLError alerts
- [x] #5 PR #4974: rag_cache/pgvector/chromadb delete handles missing tables/errors gracefully, respects ADR-123 publication fencing, closes Chroma manager, and avoids eager dir creation on delete
- [x] #6 PR #4960: claims_rebuild_service handles retiring worker health persistence and uncaught _worker_loop exceptions without stranding worker state
- [x] #7 PR #4958: Crossref._date_from_message safely ignores None/non-int date-parts
- [x] #8 Targeted pytest, ruff/mypy ratchets, suppression guard, Bandit, and pre-push code review pass
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Pre-push review (8fb1f76f) 5 Important + 1 Minor findings addressed & re-verified: 103 passed, 27 skipped (PG/live), 0 failed; ruff 12 files 0 new; mypy 10 files 0 new; static_lint_suite 117/117; zero hits in function_size and endpoint_monkeypatch ratchets.
Neon review fixes: backed dispatch_run cancel-before-bind test with real OrchestrationDB in tmp_path (clears tautology_suspect=2), added reserve_manager_media_generation(manager) in media_vector_publication.py and wired rag_cache._delete_chroma_media_vectors_fenced to reserve from manager.media_publication_database() (+in-memory test), offloaded _validate_analysis_overrides via asyncio.to_thread in writing_manuscripts.py async routes, moved env_flag_enabled import above _ORIGINAL_PROVIDER_CREDENTIAL_RUNTIME in chat_documents.py, used Mapping and clarified best-effort comment in chromadb_adapter.py, guarded empty addresses in _verify_webhook_cert_pins. Verified 7 passed, guard=0, ruff=0, TQT=None.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Remediated all Important retro findings for #5466, #5460, #5458, #4988, #4974, #4960, and #4958. ADR required: no. Verified with 109 passed pytest tests across touched suites, ruff/mypy ratchets (0 new), static_lint_suite (incl. function_size_ratchet & endpoint_monkeypatch_ratchet), suppression guard, and Bandit (0 changed-line findings).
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
