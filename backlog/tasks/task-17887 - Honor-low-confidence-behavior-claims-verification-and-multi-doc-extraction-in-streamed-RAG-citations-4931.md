---
id: TASK-17887
title: Honor low_confidence_behavior, claims verification, and multi-doc extraction
  in streamed RAG citations (#4931)
status: Done
labels:
- bug
- rag
- streaming
- retro-review
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remediate live Critical and Important retroactive findings from PR #4931. ADR required: no (bugfix aligning RAG streaming citation gating with existing non-streaming pipeline/verification.py semantics).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Honor effective low_confidence_behavior (request/profile/config) in stream_rag_events so production envs and continue/ask modes do not break normal LLM-synthesized answers or strip incremental streaming
- [x] #2 When hard citation enforcement with decline behavior runs with enable_claims=True, pass verified claims_payload to build_hard_citations instead of forcing verbatim-only matching
- [x] #3 Fix strict_extractive multi-doc citation verification when non-final chunks lack terminal punctuation, and stop pre-slicing documents[:5] before skipping empty-content docs in extract_answer()
- [x] #4 Add regression tests for production env paraphrased streaming, low_confidence_behavior continue/ask/decline, unpunctuated multi-doc extraction, and leading empty docs
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Verified: 96/96 test_streaming_executor.py + 41/41 test_rag_stream_parity.py = 137/137 passed; ruff diff-ratchet 4 files 0 findings; guard_python_suppressions_and_todos.py PASS; bandit 0 findings; mypy diff-ratchet 3 files 0 findings.
Addressed all pre-push review 28f322f4 findings: checked RAG_GUARDRAILS_STRICT=true and low_confidence_behavior=='decline' up front in _requires_strict_hard_decline so neither rag_profile nor client low_confidence_behavior can bypass strict server guardrails; wired post-buffer _verify_buffered_claims via StreamClaims/ClaimsEngine in hard_decline + enable_claims=True mode when verbatim coverage < 1.0 (while keeping allow_claims=False during buffering so provisional claims never leak); merged rolling stream claims overlays without wiping earlier sentences or losing verified claims on claims_timeout; emitted advisory hard_citations + ask note even when docs is empty; checked get_profile_kwargs for hard_from_profile_only and consistent isinstance(span_text, str) in build_extractive_hard_citations; expanded tests for RAG_GUARDRAILS_STRICT non-bypass, TLDW_PRODUCTION=1, research profile, overlay merging + timeout + hard_decline claims, empty-docs ask note, and 5-span cap. Verified 105/105 test_streaming_executor.py (+ 41/41 test_rag_stream_parity.py), ruff 0, mypy 0, guard PASS, bandit 0.
PR #6025 review fixes: routed RAG_GUARDRAILS_STRICT check through query_prep.strict_guardrails_enabled (streaming_executor.py env reads back to 0), removed 5-claim cap for post-buffer verification via StreamClaims.run_pending(claims_max_cap=None), added finally cancellation cleanup in _verify_buffered_claims, and updated _merge_stream_claims to use guardrails._claim_key while preserving intra-overlay conflicting claims.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Remediated PR #4931 Critical & Important RAG streaming citation regressions and addressed all pre-push review findings: enforced server RAG_GUARDRAILS_STRICT and decline fail-closed floor before profile/client overrides while honoring low_confidence_behavior for ambient production envs and production/research/accuracy profiles; wired post-buffer claim verification for hard_decline + enable_claims=True and non-destructive rolling claim merging across overlays/timeouts; emitted advisory hard_citations + ask notes even with empty docs; added extract_answer_spans and build_extractive_hard_citations for unpunctuated multi-doc spans and leading empty docs. Verified 105/105 unit + 41/41 integration tests, ruff 0, mypy 0, guard PASS, bandit 0.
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
