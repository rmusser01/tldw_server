---
id: TASK-17865
title: Fix pooled httpx cross-tenant cookie leakage (#5242) and message search FTS
  500/PG transaction poisoning (#5241)
status: Done
labels:
- bug
- security
- critical
- http-client
- database
- retro-review
- backend
references:
- tldw_Server_API/app/core/http_client.py
- tldw_Server_API/app/core/LLM_Calls/providers/local_adapters.py
- tldw_Server_API/app/core/DB_Management/chacha/message_store.py
- tldw_Server_API/app/core/Character_Chat/modules/character_chat.py
- tldw_Server_API/app/api/v1/endpoints/character_messages.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remediate two Critical regressions surfaced by retroactive code reviews: prevent cross-tenant Set-Cookie persistence on process-wide pooled httpx clients and remove _LocalAdapterBase.http_fetcher instance-dict shadowing (#5242 C1/I1); align ChaCha MessageStore._query_message_content with safe FTS translation and read_only PG queries so everyday punctuation/URLs never return HTTP 500 or poison PG transactions (#5241 C1/I1/I2). ADR required: no — targeted security and correctness bug fixes within existing modules.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Pooled httpx clients created by _get_httpx_client and _get_httpx_async_client reject Set-Cookie storage while preserving explicit per-request cookies (#5242 C1)
- [x] #2 _LocalAdapterBase.http_fetcher and http_streamer default to None and resolve class/module defaults without instance-dict monkeypatch shadowing (#5242 I1)
- [x] #3 MessageStore._query_message_content uses safe SQLite/PostgreSQL FTS translation with read_only=True on PG and returns empty/0 instead of HTTP 500 on everyday punctuation/URL/operator queries (#5241 C1)
- [x] #4 character_messages search propagates real DB errors cleanly and avoids stale snapshot drift between page and total counts (#5241 I1/I2)
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Verified: 204/204 passed across test_authoritative_local_adapter_snapshot.py, test_core_chat_owner_isolation.py, test_chacha_message_store.py; ruff diff-ratchet (8 files, 0 new), mypy diff-ratchet (5 files, 0 new), guard_python_suppressions_and_todos PASS, bandit 0 findings.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Fixed #5242 C1/I1 (installed _RejectAllCookiePolicy on pooled httpx clients in _get_httpx_client/_get_httpx_async_client to stop cross-tenant Set-Cookie leakage; defaulted _LocalAdapterBase.http_fetcher/http_streamer to None so instance-dict undo never shadows class patches) and #5241 C1/I1 (aligned MessageStore._query_message_content with safe SQLite/PG FTS translation and read_only=True on PG; propagated real DB search failures as HTTP 500 via raise_on_error=True). ADR required: no — targeted security and correctness bug fixes within existing modules.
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
