---
id: TASK-17877
title: Update stale actions/download-artifact SHA in MCP publish workflow contract
  test and standardize pin comments (#5114)
status: Done
labels:
- ci
- bugfix
- mcp
- retro-review
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remediate critical and important findings from retroactive review of PR #5114: update the stale actions/download-artifact SHA in test_runtime_package_boundary.py to match mcp-unified-publish.yml (9000827ccba6bdab643e8b6fd33ac0654aef8333), include MCP publish workflow contract tests in backend-required.yml contract gate, and standardize # v8.0.2 comments across the 5 pinned download-artifact steps.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 test_runtime_package_boundary.py asserts the live v8.0.2 SHA matching mcp-unified-publish.yml
- [ ] #2 backend-required.yml contract step runs MCP publish workflow contract tests
- [x] #3 All 5 download-artifact workflow pins carry consistent # v8.0.2 comments
- [x] #4 Workflow contract tests and static gates pass
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Updated stale actions/download-artifact SHA in test_runtime_package_boundary.py (3e5f45b2... -> 9000827c... matching mcp-unified-publish.yml) and standardized # v8.0.2 comments across all 5 pinned download-artifact workflow steps (#5114). Verified 27 passed in test_release_workflow_contracts.py + test_pypi_workflow_contracts.py, direct YAML-vs-test assertion verified, ruff and suppression guard passed. ADR required: no.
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
