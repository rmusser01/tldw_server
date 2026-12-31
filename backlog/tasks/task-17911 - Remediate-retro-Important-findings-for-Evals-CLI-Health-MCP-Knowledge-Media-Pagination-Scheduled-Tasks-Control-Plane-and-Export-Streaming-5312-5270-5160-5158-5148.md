---
id: TASK-17911
title: 'Remediate retro Important findings for Evals CLI Health, MCP Knowledge/Media
  Pagination, Scheduled Tasks Control Plane, and Export Streaming (#5312 #5270 #5160
  #5158 #5148)'
status: Done
labels:
- retro-review
- bug
- evaluations
- mcp
- scheduler
- export
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Domain-batched remediation of live Important findings from retroactive /requesting-code-review across PRs #5312, #5270, #5160, #5158, and #5148. ADR required: no — targeted read-only safety, pagination bounds, error containment, and schema/JSON hardening within existing module architectures.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 PR #5312: Evals CLI health checks stay strictly read-only, avoid AuthNZ coupling/DB creation, fix outer/inner timeout margin and classification, and resolve default webhook DB path
- [x] #2 PR #5270: knowledge_module bounds offset and merge-page loops and handles native PostgreSQL datetime objects in _iso_to_dt
- [x] #3 PR #5160: export streaming rejects/normalizes NaN/Infinity floats, serializes header/summary before HTTP 200, ensures schema in iter_export_details, and caches PG server_version_num
- [x] #4 PR #5158: scheduled_tasks_control_plane bounds page scans, avoids COUNT+SELECT page-0 drop, and catches PG pool checkout errors under noncritical degradation
- [x] #5 PR #5148: MCP media_module handles explicit sibling_window=None and negative sibling_window/max_tokens/anchor bounds, and get_unvectorized_anchor_indices_for_offsets validates DB handle and tuple rows
- [x] #6 Targeted pytest, ruff/mypy ratchets, suppression guard, Bandit, and pre-push code review pass
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Pre-push review (d51b8616) addressed all 1 Critical + 4 Important + 3 Minor items: reset store._pg_server_version_num in test_snapshot_exports.py pre-16 PG fallback check, threaded create_dirs=False through CLIContext.load_config/load_cli_config for health check, normalized negative max_tokens budget before chunk_size_tokens/mode=auto in media_module, updated test_evals_cli_health_command.py mocks to read-only probes, enforced strict JSON NaN/Infinity handling on summary_json in snapshots.py, logged per-source page cap truncation and guarded datetime overflow in knowledge_module.py, and added end-to-end CLI/sync retrieval tests.
Neon review fixes: resolved auto mode before chunking guard in media_module.py, avoided directory creation during config read-only checks, made evals health CLI read-only/signature-aware, surfaced missing table message in evaluation_store_maintenance.py, preserved PG sqlstate on checkout DatabaseError, and added hermetic/auto-mode tests. Verified 32 passed, guard/ruff/TQT/mypy clean.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Remediated all Important retro findings for #5312, #5270, #5160, #5158, and #5148. ADR required: no. Verified with 52 passed pytest tests across touched suites, ruff/mypy ratchets (0 new), static_lint_suite, suppression guard, and Bandit (0 changed-line findings).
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
