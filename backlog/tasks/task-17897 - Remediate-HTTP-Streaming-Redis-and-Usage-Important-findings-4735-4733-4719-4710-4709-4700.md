---
id: TASK-17897
title: 'Remediate HTTP, Streaming, Redis, and Usage Important findings (#4735, #4733,
  #4719, #4710, #4709, #4700)'
status: Done
labels:
- bugfix
- http
- streaming
- usage
- retro-review
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Batch remediation of 7 live Important findings from retroactive Carbon code reviews of PRs #4735, #4733, #4719, #4710, #4709, and #4700 across http_client, speech_chat_service, SSEStream, redis_factory, usage_tracker, and pricing_catalog. ADR required: no — bug fixes within existing modules.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 All 7 live Important findings fixed with deterministic regression tests
- [x] #2 ruff, mypy, suppression guard, and Bandit pass with 0 new issues
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Remediated 7 live Important retro findings across #4735 (bounded brotli + raw RFC 1951 deflate error sample capture in http_client.py), #4733 (estimated MP3 frame handling in speech_chat_service.py), #4719 (bounded _terminal tail and open-control-frame closure in SSEStream.done(force=True)), #4710 (CancelledError client cleanup in create_async_redis_client), #4709 (SQLite/PG symmetry and admission double-count prevention in _get_tokens_daily_ledger), and #4700 (symmetric non-decimal dot boundary in pricing_catalog._contains_model). Verified with 347 targeted pytest tests, ruff, ruff/mypy ratchets, suppression guard, Bandit (0 findings), and EOF check. ADR required: no.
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
