---
id: TASK-17901
title: 'Remediate retro Important findings for Moderation, Watchlists, MCP Broker,
  and Embeddings (#4705 #4697 #4665 #4656 #4654)'
status: Done
labels:
- retro-fix
- moderation
- watchlists
- mcp
- embeddings
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remediate 7 Important retroactive code-review findings across PRs #4705, #4697, #4665, #4656, and #4654. ADR required: no (bugfixes and test/config hardening within existing module boundaries).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 ModerationService avoids holding self._lock across cross-process FileLock waits, debounce sleeps, and disk fsync so live evaluate_text/get_effective_policy stay non-blocking (#4705)
- [x] #2 MCPCredentialBrokerService._resolve_managed_secret_material avoids unconditional backend.ensure_tables() DDL/upsert on every warm managed-secret resolution (#4697)
- [x] #3 Watchlists output endpoint wraps allocate_watchlist_output_version in error handling mapping version exhaustion to 409 and DB/RLS errors cleanly with API regression test (#4665)
- [x] #4 Embeddings test_request_batch_lifecycle.py covers callback-less stale finished worker in processing_tasks during shutdown() both empty and with queued BatchRequest (#4656)
- [x] #5 embeddings_production_config.yaml removes redundant openai.api_url that disables RequestBatcher and simplified_config.py positive_limits includes max_connections and timeout_seconds (#4654)
- [x] #6 Targeted tests, ruff/mypy ratchets, suppression guard, and full bandit -q pass with zero new findings
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Remediated all 7 Important retroactive findings across PRs #4705, #4697, #4665, #4656, and #4654: moved ModerationService file-lock/debounce/fsync writes onto dedicated write locks so live self._lock readers never stall; removed warm backend.ensure_tables() upsert in McpCredentialBrokerService._resolve_managed_secret_material; mapped Watchlists output version exhaustion to HTTP 409 and DB/RLS allocation failures to structured 500 with API regression tests; added AC #1 callback-less stale worker shutdown tests in test_request_batch_lifecycle.py; removed redundant openai.api_url from embeddings_production_config.yaml and added max_connections/timeout_seconds to simplified_config.py positive_limits. ADR required: no. Verified: 91/91 targeted tests pass, ruff/mypy ratchets 0 new findings, guard PASS, full bandit -q 0 findings, EOF PASS.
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
