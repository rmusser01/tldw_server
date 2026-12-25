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
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Remediated PR #4931 Critical & Important RAG streaming citation regressions: honored effective low_confidence_behavior (request/profile/config) so ambient production envs and production/research/accuracy profiles preserve incremental streaming, pass verified claims_payload into build_hard_citations, and apply continue/ask/decline semantics matching non-streaming verification while preserving strict buffered decline for explicit require_hard_citations, RAG_GUARDRAILS_STRICT, and decline mode; added extract_answer_spans and build_extractive_hard_citations so strict_extractive skips leading empty docs before applying the 5-span cap and verifies multi-doc unpunctuated chunks independently without cross-doc fusion. Verified 137/137 pytest, ruff 0, mypy 0, guard PASS, bandit 0.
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
