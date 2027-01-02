---
id: TASK-17876
title: Normalize OmniVoice installer SystemExit in Setup install_manager and harden
  venv probe/rollback (#5130)
status: Done
labels:
- tts
- setup
- bugfix
- retro-review
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remediate critical and important findings from retroactive review of PR #5130: catch SystemExit from clone_repository/validate_source_checkout/create_virtualenv in install_manager._install_omnivoice() so Setup provisioning never wedges; check pip presence in create_virtualenv() probe; harden _preserve_virtualenv() against non-UTF-8/corrupted pyvenv.cfg and rollback/backup failures; reject --recreate-venv with --skip-install; capture probe stderr; normalize supervisor relative python_path; add real --recreate-venv install and Setup SystemExit regression tests.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 install_manager._install_omnivoice validates source checkout and converts SystemExit to RuntimeError
- [x] #2 create_virtualenv verifies pip availability and _preserve_virtualenv handles corrupted pyvenv.cfg and rollback errors cleanly
- [x] #3 Regression tests cover Setup SystemExit normalization, pip-less venvs, corrupted pyvenv.cfg, and real --recreate-venv install path
- [x] #4 All tests and static gates pass with zero new findings
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Normalized OmniVoice installer SystemExit into RuntimeError in install_manager._install_omnivoice() and validated source checkout before venv creation; checked pip availability in create_virtualenv() probe; hardened _preserve_virtualenv() against non-UTF-8 pyvenv.cfg and backup/rollback errors; rejected --recreate-venv with --skip-install; captured probe stderr; normalized supervisor relative python_path (#5130). Verified 66/66 passed across test_omnivoice_install_readiness.py + test_install_manager_dependencies.py, 0 new ruff/mypy/guard/bandit findings. ADR required: no.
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
