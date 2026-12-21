---
id: TASK-16944
title: Phase 13 assess and mitigate Python launch advisories
status: Done
labels:
- security
- launch
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Trace the ten Phase 12 alerts against production and optional runtimes, mitigate confirmed exposure, and record residual operator checks. ADR required: no, preserve existing runtime boundaries and authentication policy.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Trace all ten advisory IDs and actual image evidence
- [x] #2 Test confirmed mitigations and verify normal behavior
- [x] #3 Record deployment limits and operator actions
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan IMPLEMENTATION_PLAN_phase13_advisories.md. ADR-019 governs request-edge security, ADR-095 is proposed only. No new architecture decision needed for enforcing existing verifier and embedded storage boundaries.
Operator confirmed use of repository profiles. No deployed image inventory available. Linux 3.12 uv pip compile for TTS_kitten_tts and multiplayer and pip-audit returned 10 distinct advisories each (297 and 286 dependencies). At 08a069dcefe pyproject.toml SHA256 cddab656a1631c288c0d6e2e3b79374683c2dfe970d7b7ad7cf091e7b16ef805. Temporary prod.txt d61189dd7bd2e3b83187e264f61a1ea0f9f4c3ba8db6ca0d5e2dda0f8544f43e and worker.txt ff3d2cc7efd5e6e2067512393df4be719128b634d41043057de46c7fe7094193 are generated inventories, no lockfile changes. OIDC policy and nonlocal client regression baseline had 9 failures and 4 passes. Review requested coverage for discovery without JWK alg and checking decoder policy, now included. Local Chroma round trip observed no orjson calls, resolved JOSE stack used cryptography. JWT tests 23 passed. Full suites restarted after app interruption.
OIDC intersected verification policy with the selected public key and declared algorithm. All 86 federation tests and 23 JWT tests passed including the discovery verifier spy. Differential Bandit and Ruff found no new non-assertion or lint findings. Shared embedded client settings guard covers six calls. Updated the optimizer sanitizer mock for the new factory.
Tests completed after restart. pytest AuthNZ_Federation 86 passed. JWT service, dual rotation, RS256 and MCP JWT tests 23 passed. ChromaDB suite, embeddings isolation, guards, health and RAG sanitizer tests 171 passed after updating the obsolete mock, 2 existing legacy API skips, 15 expected failures and 2 unexpected passes. No new Ruff or Bandit findings beyond test assertions. Seven existing files differ from whole-file formatting. Compile and diff checks passed. Verified all ten GHSA links against both pip-audit reports and ran the checklist probe with the exact JOSE versions. No production access. Plan completed and removed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Constrained JOSE algorithm selection in 4d698427be1 and limited six directory-based Chroma factories to embedded backends. All 10 alerts remain open at package level. Docs/Operations/Phase_12_launch_checklist.md records applicability, assumptions and live checks. No upgrade or waiver applied.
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
