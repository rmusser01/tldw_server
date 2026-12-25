---
id: TASK-17962
title: Phase 1 launch security fixes for credentials, request logs and dependencies
status: Done
labels:
- security
- dependencies
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remediate the launch audit in the API, WebUI and admin UI. Provider-side rotation stays with the operator.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Regressions cover sensitive request logs and browser credential injection
- [x] #2 Upgrade affected dependencies and retest, recording residual advisories
- [x] #3 Document verification, operator steps and limitations
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Preserves existing authentication, logging and package managers. Plan: IMPLEMENTATION_PLAN_phase1_launch_security.md.
Plan stages 1 and 2 complete. Production build validation, Docker credential isolation, startup masking, API path and query redaction and Sentry filtering. Both updated Bun lockfiles report zero advisories and reinstall frozen with scripts disabled. macOS Python 3.12 runtime (264 packages) and dev (329) resolutions each retain 10 distinct advisory IDs in chromadb, ecdsa, orjson and python-jose, none with a listed patch. Shared installed environment intentionally left untouched.
Verification: 33 project pytest cases, 22 isolated Python 3.12 checks (full app intercept covered in project suite), 210 WebUI tests, 15 admin tests, admin and extension type checks, XLSX round trip and package import smokes passed. Ruff, Black, ESLint, diff checks passed. Bandit clean on changed application files, B101 only for pytest assertions. Reproduced two baseline failures with original packages: admin global-error style hooks and extension VitePress Voice-to-Voice-Chat-PRD.md missing end tag. No full suite, production build or deployment. JS overrides include Vite, archive libraries and AG-UI for patched Zod compatibility. Rebuild using updated lockfiles and a fresh supported Python environment. Operator handles key rotation, historical findings and proxy log policies.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Completed Phase 1 repository hardening. Production credential guards, Docker exclusions, access-log and Sentry redaction landed in 7f35acd1ded. Refreshed both Bun dependency graphs to zero registry findings and raised Python security floors. Four Python packages still have advisories without published fixes in the audit feed.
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
