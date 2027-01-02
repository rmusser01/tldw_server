---
id: TASK-18664
title: 'Remediate RAG, Embeddings, and Chunking retroactive findings (#4927, #4915,
  #4914, #4906, #4905, #4897, #4894)'
status: Done
labels:
- rag
- embeddings
- chunking
- retro-review
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Fix 15 Important retroactive review findings across RAG evidence accumulation, Embeddings DLQ/backpressure/cache/HyDE, and Chunking regex/security logger (#4927, #4915, #4914, #4906, #4905, #4897, #4894). ADR required: no (bug fixes preserving existing RAG/Embeddings/Chunking contracts).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Fix evidence_accumulator.py initial_results preservation & stop_reason clobbering (#4927)
- [x] #2 Fix dlq_requeue.py error mapping & Redis 7 ACL check (#4915) and API_Deps/backpressure.py dynamic stream names + bytes decoding (#4914)
- [x] #3 Fix multi_tier_cache.py legacy Redis expires_at=0 write amplification, max_entries<=0 preflight, _service_cache locking/temp-file race, and atomic L3 trim/invalidate (#4906)
- [x] #4 Fix Embeddings/hyde.py non-whitespace CJK/Thai question acceptance (#4905), Chunking/regex_safety.py cumulative deadline + config.txt default (#4897), and Chunking/security_logger.py FD finalizer + guarded loguru._logger import (#4894)
- [x] #5 Targeted pytest suites and ruff/mypy/guard/bandit checks pass with zero new findings
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Verified: 117 passed, 31 skipped across 10 RAG/Embeddings/Chunking pytest suites; ruff 9 files 0 findings; guard_python_suppressions_and_todos.py PASS; mypy --base origin/dev 8 files 0 new findings; bandit 0 new findings.
Neon review fixes: renumbered TASK-17890 -> TASK-18664 to avoid origin/dev collision, removed 2 stub_injection findings by patching create_sync_redis_client and regex_safety._matcher, moved 2 endpoint monkeypatches to home modules (embeddings_requests._get_redis_client and Audit_DB_Deps.get_audit_service_for_user), normalized Path(path) + initialized self._fields in _FallbackRotatingSink, anchored FakeLoop clock to real loop time with 60s budget, guarded default_ttl > 0 and decoded bytes keys in L3 _trim_writes. Verified 8 passed, 0 endpoint patches, guard=0, ruff=0, TQT=None.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Remediated 15 Important retroactive review findings across #4927, #4915, #4914, #4906, #4905, #4897, and #4894 (evidence_accumulator initial_results & stop_reason, dlq_requeue error mapping & Redis 7 ACL check, backpressure dynamic streams & bytes decoding, multi_tier_cache legacy TTL/max_entries<=0/locking/atomic L3 trim, HyDE CJK/Thai acceptance, regex_safety cumulative deadline & config.txt default, security_logger finalizer & guarded loguru import). ADR required: no.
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
