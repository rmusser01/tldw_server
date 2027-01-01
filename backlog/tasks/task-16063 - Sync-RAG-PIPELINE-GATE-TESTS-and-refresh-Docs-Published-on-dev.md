---
id: TASK-16063
title: Sync RAG_PIPELINE_GATE_TESTS and refresh Docs/Published on dev
status: Done
labels:
- ci
- docs
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Register the four merged RAG pipeline test files missing from Helper_Scripts/ci/path_classifier.py::RAG_PIPELINE_GATE_TESTS (and .github/workflows/backend-required.yml) and refresh Docs/Published via Helper_Scripts/refresh_docs_published.sh so dev CI gates pass cleanly.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 test_rag_pipeline_gate_lists_every_pipeline_test_file passes
- [ ] #2 test_docs_published_refresh.py passes with exact Docs/Published parity
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR assessment: No new ADR needed; restores compliance with existing CI workflow and Docs/Published parity contracts.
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
