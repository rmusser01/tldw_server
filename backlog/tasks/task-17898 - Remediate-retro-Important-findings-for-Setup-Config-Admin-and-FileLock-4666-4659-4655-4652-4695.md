---
id: TASK-17898
title: 'Remediate retro Important findings for Setup, Config Admin, and FileLock (#4666,
  #4659, #4655, #4652, #4695)'
status: Done
labels:
- retro-review
- setup
- config
- infrastructure
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Batch remediation of 7 live Important findings from retroactive Carbon code reviews of PRs #4666, #4659, #4655, #4652, and #4695. ADR required: no (targeted bugfixes within existing Setup, Config Admin, and FileLock contracts).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Setup/model_asset_publication.py guards symlinked setup-owner markers and dir-vs-file collisions (#4666)
- [x] #2 endpoints/config_admin.py redacts comma-delimited and underscore/plural credential options (#4659)
- [x] #3 Setup/install_manager.py detects private index env vars (#4655)
- [x] #4 Infrastructure/distributed_lock.py fails fast on permanent os.open OSErrors and endpoints/setup.py maps TimeoutError/OSError to 503 (#4652)
- [x] #5 cli/wizard/utils/detect.py CUDA probe avoids breaking wizard subprocess tests (#4695)
- [x] #6 Regression tests and static/security gates pass
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
PR #6042 review fixes: wrapped remaining OSError paths in FirstRunStateStore._save_unlocked and _writer_marker into FirstRunStateReadError (consistent 503 mapping), and patched FirstRunStateStore._atomic_write directly in test_setup_config_lock_retro_fixes.py.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Remediated 7 live Important retro findings across #4666 (model_asset_publication.py orphan stage symlink/size guard and _preserve_additions dir-vs-file collision ValueError), #4659 (config_admin.py comma delimiter and underscore/plural credential option redaction), #4655 (install_manager.py private_index detection for PIP_*/UV_* index env vars), #4652 (FileLock fail-fast on permanent os.open OSErrors and setup.py 503 mapping for TimeoutError/OSError), and #4695 (tests/wizard/conftest.py host nvidia-smi isolation preserving test_cuda_detection.py). Verified with 310 targeted pytest tests, ruff, ruff/mypy ratchets, suppression guard, Bandit (0 findings), and EOF check. ADR required: no.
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
