---
id: TASK-16149
title: POST /embeddings applies allowed_models to a user's own key; RAG and notes
  paths do not
status: To Do
created_date: 2026-12-10 07:26
labels:
- embeddings
- backend
- follow-up
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
POST /embeddings enforces the admin override's allowed_models on every key (core/Embeddings/request_execution.py, override_snapshot.enforce(model)). The RAG, eval and notes embedding paths skip allowed_models for a user's own key (TASK-15582), as the TASK-15571 owner rule says: the allowlist applies to the server key, while disabled providers and denied_models apply on every key. Align POST /embeddings with that rule. Found in TASK-13950.222 PR K design (R9).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 POST /embeddings runs a model off allowed_models on the user's own key, and refuses it on the server key with 403 model_not_allowed
- [ ] #2 A model on denied_models is still refused on every key, with tests for both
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
