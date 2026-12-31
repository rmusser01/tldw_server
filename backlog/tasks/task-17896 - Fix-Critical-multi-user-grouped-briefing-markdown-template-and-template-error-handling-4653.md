---
id: TASK-17896
title: Fix Critical multi-user grouped_briefing_markdown template and template error
  handling (#4653)
status: Done
labels:
- bugfix
- critical
- watchlists
- retro-review
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remediates Critical finding C1 and Important findings I1-I2 from retroactive Carbon code review of PR #4653: fix group.items -> group["items"] in Watchlists/template_store.py:_PUBLISHED_TEMPLATES[grouped_briefing_markdown], include RuntimeError in outputs_service._OUTPUTS_TEMPLATE_EXCEPTIONS, and map OutputTemplateError to non-retryable ReadingDigestJobError in reading_digest_jobs.py. ADR required: no — bug fixes within existing Watchlists/Outputs/Collections modules.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Published multi-user grouped_briefing_markdown template uses group["items"] and renders with group_items()
- [x] #2 outputs_service catches RuntimeError/RecursionError into OutputTemplateError (422 on preview)
- [x] #3 reading_digest_jobs maps OutputTemplateError to non-retryable ReadingDigestJobError
- [x] #4 All tests, ruff, mypy, suppression guard, and Bandit pass with 0 new findings
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Fixed Critical C1 (group.items -> group["items"] in Watchlists/template_store.py:_PUBLISHED_TEMPLATES[grouped_briefing_markdown]), Important I1 (RuntimeError/RecursionError in outputs_service._OUTPUTS_TEMPLATE_EXCEPTIONS + structured warning log), and Important I2 (OutputTemplateError -> non-retryable ReadingDigestJobError in reading_digest_jobs.py). Verified 34/34 targeted + 15/15 watchlist_reports_api tests, direct ruff, ruff/mypy ratchets, guard, Bandit 0.
Addressed pre-push review feedback: reset AuthNZ settings cache so multi-user load_template deterministically hits _PUBLISHED_TEMPLATES (is_published=True, read_only=True), fixed owner_id=42 int typing, added __cause__ and finish_reading_digest_run error assertions. Verified 34/34 pytest and direct ruff/mypy 0.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Fixed Critical multi-user grouped_briefing_markdown template bug and template error handling from PR #4653 (34/34 targeted + 15/15 reports API tests pass; ruff/mypy/guard/Bandit 0 new findings).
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
