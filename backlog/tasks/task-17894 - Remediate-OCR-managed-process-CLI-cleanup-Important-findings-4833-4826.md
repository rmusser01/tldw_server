---
id: TASK-17894
title: 'Remediate OCR managed process & CLI cleanup Important findings (#4833, #4826)'
status: Done
labels:
- bugfix
- ocr
- retro-review
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Batch remediation of 6 live Important findings from retroactive Carbon code reviews of PRs #4833 and #4826: managed_processes cleanup/pgid/shutdown-wait races and OCR CLI BaseException/psutil cleanup guards. ADR required: no — bug fixes within existing OCR managed process and CLI modules.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 All 6 Important findings from #4833 and #4826 fixed with deterministic unit tests
- [x] #2 ruff, mypy, suppression guard, and Bandit pass with 0 new issues
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Remediated all 6 live Important findings across PRs #4833 and #4826 in OCR managed_processes.py, _process_cleanup.py, and cli.py with 6 new regression tests (70/70 OCR unit/shutdown/CLI tests pass; ruff/mypy/guard/Bandit 0 new findings).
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
