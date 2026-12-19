---
id: TASK-16545
title: Verify Google search diagnostics omit private result data
status: Done
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The sanitizer test still requires a redacted result dump removed by TASK-15721.2293. Check that only safe diagnostics reach logs and matching results reach the caller.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Check query, title, URL, snippet and credentials are absent from diagnostics with a positive capture control.
- [x] #2 Preserve returned evidence and verify search and sanitizer tests offline.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Test-only follow-up to TASK-15721.2293. Reproduced on dev and the #5129 integration. Plan: capture the real logger with an offline response, assert evidence delivery and privacy, verify search suites.
115 checks passed across test_phase3_3_sanitizers.py, test_websearch_core.py and test_web_fallback.py. The offline Google response reaches the caller intact while Loguru records the item count and excludes the query, title, URL path, credentials and snippet. No production change or known skipped cases.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Replaced the stale Google dump assertion with a real log capture and positive result checks. Test-only follow-up to 246b3ca9ccb.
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
