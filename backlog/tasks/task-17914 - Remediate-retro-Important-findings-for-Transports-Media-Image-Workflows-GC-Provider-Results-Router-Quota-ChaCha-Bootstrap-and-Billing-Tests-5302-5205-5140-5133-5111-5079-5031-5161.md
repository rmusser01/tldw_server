---
id: TASK-17914
title: 'Remediate retro Important findings for Transports, Media/Image, Workflows
  GC, Provider Results, Router Quota, ChaCha Bootstrap, and Billing Tests (#5302 #5205
  #5140 #5133 #5111 #5079 #5031 #5161)'
status: Done
labels:
- retro-review
- bug
- mcp
- media
- workflows
- quota
- billing
- chacha
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Domain-batched remediation of live Important findings from retroactive /requesting-code-review across PRs #5302, #5205, #5140, #5133, #5111, #5079, #5031, and #5161. ADR required: no — targeted concurrency/lifecycle hardening, bounded streaming decompression, normalized provider text extraction, redirect allowlist/deadline parity, sargable quota queries with rotation lineage, workflow GC path/index safety, and Postgres billing test parity within existing module architectures.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 PR #5302: ChaCha schema_bootstrap avoids unlocked WAL conversion and falls through to FileLock on transient preflight races; sqlite_schema flashcard FTS savepoint rolls back on BaseException without masking errors
- [x] #2 PR #5205: provider_results normalizes empty strings and SSE block lists via shared helper; DocumentGeneratorService rejects blank content; quiz/osce/Data_Tables guard OpenAI envelopes on None content
- [x] #3 PR #5140: MCP smoke LiveHttpTransport and call_openai_compatible enforce Accept-Encoding: identity and bounded aiter_raw decompression, fix no-any-return, and catch RecursionError
- [x] #4 PR #5133: StdioExternalTransport strongly tracks/awaits cleanup tasks and passes proc to _drain_stderr; WebSocket transports finalize local futures in finally/_discard_pending without leaking unretrieved exceptions
- [x] #5 PR #5111: fetch_image_bytes normalizes max_bytes and maps ResponseTooLargeError to 'image content too large'; ImageOperation logs root-cause warnings and increases json_limit headroom; Model Studio validates redirect hops against host allowlist
- [x] #6 PR #5079: router_quota uses sargable PG/SQLite bounds, removes api_keys user_id inner join mismatch, and admin_router_analytics_service rolls up rotated virtual key lineage
- [x] #7 PR #5031: media_ingest allocates one per-step workdir root for multi-source steps; Workflows_DB normalizes canonical_path/aliases and avoids O(MxN) unindexed LIKE scan; artifact GC runs off event loop and classifies retained references
- [x] #8 PR #5161: test_admin_billing_endpoints marks Postgres param with integration+postgres, seeds >51 orgs with native PG column types and response mapping check, and adds non-matching status row
- [x] #9 Targeted pytest, ruff/mypy ratchets, suppression guard, Bandit, and pre-push code review pass
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Neon review fixes: inverted SQLITE_UTC_DAY into DB_Management/router_quota.py with sqlite_utc_day_expr (clears layering/DB_Management import ratchets), extracted _ensure_workflow_artifacts_schema_sqlite and _allocate_ingest_step_dirs (clears function size ratchets), cleared ruff F401/I001 and TQT stub_injection/tautology_suspect, guarded empty choices in auto_boundary_assistant._extract_llm_response_text, added proportional max_raw_bytes and unused_data rejection in smoke clients, scrubbed URL query params in image_operation logs, shared cross-origin redirect auth stripping in image_format_utils, and added SQLite rotation/fractional-UTC-day execution test.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Remediated all live retro Important findings across PRs #5302, #5205, #5140, #5133, #5111, #5079, #5031, and #5161 with pytest, ruff, mypy, Bandit, static lint suite, and ratchet checks passing.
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
