---
id: TASK-16147
title: HF remote-code allowlist falls back to *stella* when config sets none
status: To Do
created_date: 2026-12-10 03:27
labels:
- security
- embeddings
- backend
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
When neither TRUSTED_HF_REMOTE_CODE_MODELS nor [Embeddings] trusted_hf_remote_code_models is set, config.py (TRUSTED_HF_REMOTE_CODE_MODELS lambda, ~1620) falls back to ["*stella*"], an fnmatch pattern that matches any HuggingFace repo id containing "stella". provider_runtime._hf_trusts_remote_code then loads such a model with trust_remote_code=True. ALLOWED_EMBEDDING_MODELS is empty by default, so a caller-named model on POST /embeddings, the workflow embed step, /audio/segment/transcript or vector-store create-from-media can name an arbitrary repo and have its code run locally. The shipped config.txt lists exact ids (NovaSearch/stella_en_400M_v5, BAAI/bge), so a default install is not affected. Found in TASK-13950.222 PR J review (P2).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The fallback lists exact model ids (the two NovaSearch stella ids), not a wildcard
- [ ] #2 A test pins that a repo id merely containing stella is not trusted when no config value is set
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->

<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [ ] #1 Acceptance criteria completed
- [ ] #2 Tests or verification recorded
- [ ] #3 Documentation updated when relevant
- [ ] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [ ] #6 Known skips or blockers documented
<!-- DOD:END -->
