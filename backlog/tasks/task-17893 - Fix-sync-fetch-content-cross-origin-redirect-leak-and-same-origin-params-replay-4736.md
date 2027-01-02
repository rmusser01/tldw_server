---
id: TASK-17893
title: Fix sync fetch content cross-origin redirect leak and same-origin params replay
  (#4736)
status: Done
labels:
- http-client
- security
- critical
- retro-review
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Fix live Critical and Important retroactive review findings from PR #4736 in http_client.py: route sync fetch(..., content=...) through _RedirectHop instead of permanently binding content in request_io_kwargs (preventing cross-origin body leaks on 301/302/303 and 307/308), and unconditionally clear params on _RedirectHop.follow() per RFC 9110. ADR required: no (bug/security fix preserving redirect policy contract).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Route sync fetch content= through _RedirectHop and pass hop.content per hop instead of static request_io_kwargs
- [x] #2 Clear params unconditionally in _RedirectHop.follow() so same-origin query-less Location targets do not replay original params
- [x] #3 Add regression tests covering sync+async content discard on 302, cross-origin 307 GET+content refusal, and same-origin query-less redirect params clearing
- [x] #4 Targeted http_client pytest suites and ruff/mypy/guard/bandit checks pass with zero new findings
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Verified: 187 passed, 0 failed across test_redirect_policy.py, test_http_client_error_capture.py, and test_httpx_proxy_settings.py; ruff 2 files 0 findings; guard_python_suppressions_and_todos.py PASS; bandit 0 findings.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Fixed live Critical cross-origin content= body leak in sync fetch() (routing content through _RedirectHop instead of static request_io_kwargs) and Important RFC 9110 same-origin params replay in _RedirectHop.follow() from PR #4736. ADR required: no.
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
