---
id: TASK-17892
title: 'Remediate Skills, MCP tool execution, and ChaCha runtime retroactive findings
  (#4809, #4807, #4805, #4776, #4774)'
status: Done
labels:
- skills
- mcp
- chacha
- retro-review
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Fix 9 Important retroactive review findings across Skills reconciliation/updates/endpoints, /skills command discovery, MCP dry-run/validation/external tool routing, and ChaCha runtime disposal (#4809, #4807, #4805, #4776, #4774). ADR required: no (bug fixes preserving existing contracts).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Fix Skills shared_scan caller ChaChaOperation inheritance / cancellation trap and invalid SKILL.md debounce poison (#4809)
- [x] #2 Fix Skills _update_skill_locked non-UTF-8 pre-validation before disk/DB mutation and execute_skill SkillValidationError->400 mapping (#4776)
- [x] #3 Fix /skills _list_invocable_skills to include user-only disable_model_invocation=True skills (#4774)
- [x] #4 Fix MCP dry-run authz-before-sanitization oracle, validate_only idempotency_key forwarding, and indexed_only external tool discovery (#4807)
- [x] #5 Fix ChaCha runtime _start_init.finish() releasing _cache_lock before calling _dispose() (#4805)
- [x] #6 Targeted pytest suites and ruff/mypy/guard/bandit checks pass with zero new findings
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Addressed all pre-push review findings: resolved registered module_id by instance identity in external_federation_module.py, switched dry_run pre-sanitization gate in security.py to is_write=False so argument-dependent read calls pass while unauthorized callers still get 403 before sanitization, reused _read_skill_file_map in _validate_remaining_bundle_utf8, attached shared_scan discard callback unconditionally, and upgraded tests to exercise real production wiring. Verified 27/27 targeted pytest, ruff, mypy, guard, and Bandit 0.
Neon review fixes: extracted _precheck_dry_run_permissions and _sanitize_and_snapshot_tool_args on ToolExecutionSecurity (check_tool_call <= 300 lines), prechecked dry-run permissions with real is_write for standard BaseModule subclasses, skipped refresh_module_registries when unregistered, cleaned up runtime executor in test try/finally. Verified 21 passed (test_skills_mcp_chacha_retro_fixes.py + test_named_dry_run.py), guard=0, ruff=0, TQT=None.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Remediated 9 Important findings across PRs #4809, #4807, #4805, #4776, #4774 with 8 new deterministic regression tests (248/248 unit/retro tests pass; ruff/mypy/guard/Bandit 0 new findings).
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
