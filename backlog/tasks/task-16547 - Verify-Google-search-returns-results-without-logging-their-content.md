---
id: TASK-16547
title: Verify Google search returns results without logging their content
status: Done
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The sanitizer test expects a redacted result dump after 246b3ca9ccb removed it. Preserve the privacy boundary and check that callers still receive the original content.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Capture Google search logging and reject query, URL, title and snippet exposure.
- [x] #2 Verify that the parsed results retain the original URL and snippet.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR assessment — No new decision. This test-only change enforces the existing provider behavior. ADR-311 concerns provider registration. Reproduce on dev, exercise the real logger with an offline response, verify sanitizer and search coverage.
On dev 09656feb2df the sanitizer module produced one failure in the obsolete lazy-logging assertion and 21 passes.
The sanitizer module now passes all 22 cases. Offline provider and search run passed 207 with 20 external or credentialed cases skipped. Injecting a lazy debug log for each of four synthetic fields independently tripped the assertion. Ruff passed and Bandit reported no new finding.
Updated the test documentation. No production, API or operator change. The task and sanitizer run passed 37 checks. Shard coverage and the task ID scan passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Exercise the live logging path with a fake HTTP response, reject query and result content in the logs and check the caller receives the original result. No provider behavior changed.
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
