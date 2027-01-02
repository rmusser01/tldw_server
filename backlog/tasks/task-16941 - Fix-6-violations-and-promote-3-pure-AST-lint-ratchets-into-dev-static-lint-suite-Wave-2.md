---
id: TASK-16941
title: Fix 6 violations and promote 3 pure-AST lint ratchets into dev static lint
  suite (Wave 2)
status: Done
labels:
- ci
- backend
- lint
- ratchet
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Fix the 6 pre-existing regressions blocking db-management-logic-imports, endpoint-monkeypatch, and function-size ratchets on dev without rubber-stamping baselines, and promote all 3 into DEV_STATIC_LINT_TESTS per ADR-324 (allowing git-only subprocess usage in bare-Python dev lint contract tests).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Break persona_state_store -> core.Persona.live_claims DB-loading cycle without adding upward imports
- [x] #2 Retarget slides endpoint monkeypatches in test_slides_api.py to slides_generator so slides.py count is <= 21
- [x] #3 Trim _serve_voice_socket (<=300), ChromaDBManager.process_and_store_content (<=495), and _handle_job (<=420) via focused helper extraction with behavior preserved
- [x] #4 Promote test_db_management_logic_imports.py, test_endpoint_monkeypatch_ratchet.py, and test_function_size_ratchet.py into DEV_STATIC_LINT_TESTS and update test_static_lint_suite.py to allow git-only subprocess usage
- [x] #5 Targeted unit tests, full static lint suite, ruff, mypy, Bandit, and backlog checks all pass
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR check: ADR required: no (governed by Docs/ADR/324-dev-pr-backend-static-ratchets.md). ID verified > highest open PR task ID (TASK-16937) and PR 1 (TASK-16940).
Verification on origin/dev (b4b891ee9fe):
- Wave 2 ratchets (test_db_management_logic_imports, test_endpoint_monkeypatch_ratchet, test_function_size_ratchet): 29 passed, 0 failed
- Full static_lint_suite.py --run --base origin/dev (Python 3.12.13): 146 passed, 0 failed
- CI contract + backlog checks (test_static_lint_suite, test_backlog_task_format_ratchet, test_check_backlog_task_ids): 22 passed
- Targeted Python 3.12.13 unit tests (test_chacha_persona_state_store, test_persona_sessions, test_voice_ws_auth, test_chromadb_manager, prompt_studio jobs_worker unit suite): 153 passed, 0 failed (1 skipped, 15 xfailed, 2 xpassed)
- Targeted Slides chat-history API tests (test_slides_api.py -k 'chat_history or generate_from_chat'): all passed (exit 0)
- ruff diff-ratchet (8 files): 0 new findings; mypy: 0 new findings on modified lines; bandit -q -ll: 0 findings; guard_python_suppressions_and_todos.py --base origin/dev: 0 findings
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Fixed all 6 pre-existing regressions blocking db-management-logic-imports, endpoint-monkeypatch, and function-size ratchets without rubber-stamping baselines, updated test_static_lint_suite.py to permit git-only subprocess usage while still forbidding Python/app subprocesses, and promoted all 3 ratchets into DEV_STATIC_LINT_TESTS per ADR-324.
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
