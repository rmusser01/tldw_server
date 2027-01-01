---
id: TASK-16412
title: Port remaining native qualification fixes from closed PR 4264
status: In Progress
labels:
- ci
- bugfix
- voice-assistant
- security
- web-scraping
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Port the four non-superseded production fixes and targeted unit tests from closed PR #4264 onto dev: (1) pin opentelemetry-api>=1.44.0,<1.46.0 for FastAPI native logging compatibility, (2) loop thread.join on early wakeup in egress._getaddrinfo_with_timeout, (3) route VoiceAssistant intent_parser and router LLM calls through llm_gateway with nested JSON parsing and sanitized error logs, and (4) loop asyncio.wait on early wakeup in Web_Scraping PreflightRuntimeControls cleanup deadlines. No new ADR is needed (bugfixes and dependency pin under existing contracts).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 opentelemetry-api>=1.44.0,<1.46.0 pin added to pyproject.toml
- [x] #2 egress._getaddrinfo_with_timeout loops on early join wakeups within the remaining budget with passing unit tests
- [x] #3 VoiceAssistant intent_parser and router use llm_gateway.perform_chat_api_call_async with extract_response_content, nested JSON parsing, sanitized errors, and passing unit tests
- [x] #4 PreflightRuntimeControls cleanup waits loop on early wakeups within deadlines with passing unit tests
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Ported the 4 non-superseded production fixes and matching unit/e2e tests from closed PR #4264 onto dev: pyproject.toml (opentelemetry-api>=1.44.0,<1.46.0), egress.py (early join wakeup loop), VoiceAssistant/intent_parser.py and router.py (llm_gateway.perform_chat_api_call_async + extract_response_content + nested JSON parsing + sanitized error logging), and Web_Scraping/preflight/context.py (early wait wakeup loops). Verified: 264 passed (test_egress, test_llm_action_gateway, test_phase3_preflight_browser, test_backlog_task_format_ratchet), 73 passed (test_e2e_pipeline, test_intent_parser, test_ws_integration), ruff check clean, Bandit clean (0 findings), check_backlog_task_ids clean. ADR assessment: no new ADR required (bugfixes and dependency pin within existing contracts).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Ported the four non-superseded production fixes and targeted unit/e2e tests from closed PR #4264 cleanly onto dev: (1) opentelemetry-api>=1.44.0,<1.46.0 pin in pyproject.toml, (2) early join wakeup loop in egress._getaddrinfo_with_timeout, (3) VoiceAssistant intent_parser and router cutover to llm_gateway.perform_chat_api_call_async with extract_response_content, nested JSON parsing, and sanitized error logs, and (4) early wait wakeup loops in Web_Scraping PreflightRuntimeControls cleanup deadlines. Verified 264 + 73 targeted tests passing, ruff/Bandit/backlog-format/unique-ID gates clean. Known pre-existing dev baseline failures observed outside touched files (Admin shards in test_required_workflow_contracts and Workflows/adapters/rag/search.py in test_private_coercion_ratchet).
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
