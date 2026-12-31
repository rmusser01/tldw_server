---
id: TASK-18748
title: 'Consolidate 6 Retroactive Critical and Important Findings PRs Wave 2 (#6002,
  #6027, #6052, #6055, #6072, #6080)'
status: Done
labels:
- backend
- retro
- audit
- rollup
- priority
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Wave 9 high-priority rollup consolidating 6 conflicting armed retroactive Critical/Important findings and forensic audit PRs (#6002 HTTP cookie isolation & ChaCha FTS query alignment, #6027 TTS adapter fixes, #6052 Persona/VN/Slides fixes, #6055 Evals/Knowledge/Export fixes, #6072 RAG/MCP/Chatbooks/Notes fixes, #6080 forensic audit wiring/contracts/docs) cleanly onto origin/dev. ADR required: no — consolidates existing bugfix and contract-hardening PRs with no new architectural decisions.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 All 6 retroactive findings PRs (#6002, #6027, #6052, #6055, #6072, #6080) cleanly consolidated onto origin/dev with all conflicts resolved
- [x] #2 All affected backend test suites pass
- [x] #3 Python static gates (guard, ruff, mypy, static_lint_suite, Bandit, Docs/Published parity, OpenAPI/backlog ratchets) pass with zero new findings
- [x] #4 Pre-push adversarial code review passes with all Critical and Important findings resolved
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Consolidated #6002 (7d01ed4080b), #6027 (8f35f52e0f8), #6052 (3b4f7d57e6d), #6055 (5f47fc2a2a5), #6072 (36987a2fc25), and #6080 (c589cf985d8) onto origin/dev. Remediated Critical #1 (preview.py delegated caller ratchet), Important #1 (ChaChaNotes_DB.py dangling TYPE_CHECKING stub), Minor #1, and 2 merge-seam test assertions in 91d246e1e59; re-audit signed off Ready to push: Yes. ADR required: no.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Wave 9 rollup consolidates 6 retroactive Critical/Important findings and forensic audit PRs (#6002, #6027, #6052, #6055, #6072, #6080) cleanly onto origin/dev with zero ruff/mypy/Bandit/static-lint/delegated-caller regressions, 2/2 Docs/Published & 4/4 backlog format parity, 5/5 frontend Vitest & 0 shared-hooks failures, 1,037+ backend tests passing (55 passed, 1 skipped, 0 failed post-fix), and adversarial re-audit approval.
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
