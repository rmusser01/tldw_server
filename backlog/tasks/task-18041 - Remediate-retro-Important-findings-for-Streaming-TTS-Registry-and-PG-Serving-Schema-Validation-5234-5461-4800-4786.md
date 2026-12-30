---
id: TASK-18041
title: 'Remediate retro Important findings for Streaming, TTS Registry, and PG Serving
  Schema Validation (#5234 #5461 #4800 #4786)'
status: Done
labels:
- retro-review
- bugfix
references:
- tldw_Server_API/app/core/Chat/streaming_utils.py
- tldw_Server_API/app/core/Infrastructure/provider_registry.py
- tldw_Server_API/app/core/TTS/adapter_registry.py
- tldw_Server_API/app/core/DB_Management/admin_storage.py
- tldw_Server_API/app/services/startup_auth.py
- tldw_Server_API/app/core/AuthNZ/workspace_integration_schema.py
- tldw_Server_API/app/core/AuthNZ/database.py
- tldw_Server_API/tests/test_streaming_tts_pg_auth_retro_fixes.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remediate live retroactive code-review Important findings from PRs #5234, #5461, #4800, and #4786. ADR required: no (bug fixes and defensive schema/resource-lifecycle guards within existing modules).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Fix #5234 streaming_utils resistant-reader timeout partial_save_callback/tldw_message_id, watchdog drain vs close timeout, and _close_once ValueError claim
- [x] #2 Fix #5461 TTSAdapterRegistry adapter_disposer_async wiring and sync get_adapter post-materialization disable disposal
- [x] #3 Fix #4800 non-owner PG serving schema validation for public.admin_dependency_health_history (+ index) and public.admin_settings
- [x] #4 Fix #4786 non-owner PG serving startup validation for the 5 workspace integration/Telegram tables and 7 retention/lookup indexes
- [x] #5 Regression tests, ruff, mypy, Bandit, static_lint_suite, suppression guard, and pre-push review pass
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Verified: pytest 200/200 passed across retro + streaming + provider registry + TTS + admin storage + workspace integration suites; ruff 8 files 0 new; mypy 7 files 0 new; Bandit 0 HIGH/MEDIUM; static_lint_suite.py 117/117; suppression guard passed.
Neon review fixes: extracted _settle_resistant_stream_partial (keeps create_streaming_response_with_timeout <= 300 lines and emits moderation error frame on moderation failure), validated non-partial predicates and ON CONFLICT unique/PK indexes in validate_admin_storage_pg and validate_workspace_integration_schema_pg, disposed evicted adapter on register_adapter replacement, made slow-aclose test assert non-cancel cooperative path, cleared TQT stub_injection/tautology_suspect and ruff style hits.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Remediated retro Important findings for PRs #5234, #5461, #4800, and #4786: resistant-reader partial settlement & tldw_message_id, watchdog drain headroom, _close_once generator-already-executing retry, ProviderRegistryBase & TTSAdapterRegistry live-disable adapter disposal, and non-owner PG serving schema validation for admin_storage and workspace/Telegram integration tables/indexes. ADR required: no.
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
