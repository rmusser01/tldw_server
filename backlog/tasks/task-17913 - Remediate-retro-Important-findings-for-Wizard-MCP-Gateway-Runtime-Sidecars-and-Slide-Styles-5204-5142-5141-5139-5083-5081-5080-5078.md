---
id: TASK-17913
title: 'Remediate retro Important findings for Wizard, MCP Gateway/Runtime, Sidecars,
  and Slide Styles (#5204 #5142 #5141 #5139 #5083 #5081 #5080 #5078)'
status: Done
labels:
- retro-review
- bug
- wizard
- mcp
- slides
- packaging
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Domain-batched remediation of live Important findings from retroactive /requesting-code-review across PRs #5204, #5142, #5141, #5139, #5083, #5081, #5080, and #5078. ADR required: no — targeted verification hardening, cooperative event-loop yielding, atomic bootstrap validation, canonical UTC sorting, thread-safety locking, wizard env/INI hardening, and test atomicity fixes within existing module architectures.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 PR #5204: unit test guards pyproject.toml package-data and pack-to-CSS parity; smoke_installed_server verifies wheel origins, non-empty CSS, and resolve_builtin_visual_style
- [x] #2 PR #5142: CommandRuntimeExecutor yields cooperatively on long pure-transform chains so timeout_seconds cancels cleanly; non-ASCII inline UTF-8 validation capped and select_lines closes generators
- [x] #3 PR #5141: bootstrap_profile_gateway validates profiles and seeds/verifies default_preset_id before persisting configured profiles and retries transient concurrent delete TOCTOU
- [x] #4 PR #5139: SQLiteMCPStore normalizes updated_at with fixed-width UTC microseconds via GLOB + payload parse; InMemoryProfileAssignmentStore guards coupled caches with Lock; RaisingAssignmentStore overrides get_gateway_default_assignment
- [x] #5 PR #5083: profile_verify rejects nonmatching 2xx bodies for --check-provider and WebUI / and honors config.txt [UI]/[Docs] quickstart_url
- [x] #6 PR #5081: wizard _deployment_env scrubs ambient deployment/AuthNZ env vars; verify fails on missing --env-file; follow-up commands preserve raw_values for docker-multi-postgres; db rejects SINGLE_USER_FIXED_ID<=0 before auth DB creation; init --install-dir inside checkout honors install_dir
- [x] #7 PR #5080: test_start_sidecars_lifecycle writes PID markers atomically and waits for non-empty content; start-sidecars.sh clears retry_pid before check_children and guards sleep 0.1
- [x] #8 PR #5078: _update_ini_section rejects newlines, escapes %, avoids ConfigParser inline-comment value corruption, and returns actual changed_keys for dry-run diffs
- [x] #9 Targeted pytest, ruff/mypy ratchets, suppression guard, Bandit, and pre-push code review pass
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Verified 211/211 unit/integration tests + 16/16 preset/style_packs tests (224 unique passed, 0 failed); ruff diff-ratchet 15 files 0 findings; mypy diff-ratchet 7 files 0 new; static_lint_suite 117/117; suppression guard passed; Bandit 0 total findings; 0 hits in function_size and endpoint_monkeypatch ratchets.
Pre-push review (f893d5c3) 2 Critical + 3 Important + 3 Minor findings addressed & re-verified (_load_deployment_env ValueError fallback, _replace_ini_value EOF comment newline handling, init --profile uses_structured_postgres override, verify --profile missing --env-file guard, _deployment_env scrubbing scoped to existing env_path, profile_verify [UI]/[Docs] if/elif parity, real repo-root fixture and threaded lock tests).
Neon review fixes: passed raw_values=profile_uses_structured_postgres(profile) into profile_verify._env_values_for_profile (with ValueError fallback), handled ValueError in wizard providers (--json error payload + exit code 2), avoided hoisting '#'-prefixed secret values as comments in _replace_ini_value, closed _iter_stdin_lines generator in _pure_grep finally block, replaced threading blind-except with ThreadPoolExecutor in test (+regression coverage). Verified 30 passed, guard=0, ruff=0, TQT=None.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Remediated all live Important retro-review findings across PRs #5204, #5142, #5141, #5139, #5083, #5081, #5080, and #5078 with regression tests and full static/security gate verification.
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
