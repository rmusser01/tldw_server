---
id: TASK-18440
title: Settle all chat tokens and report a daily call limit outage as our own
status: To Do
labels:
- chat
- billing
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the review of merge 9359cc884b3 into PR 6035. Neither lets a call through or leaks anything.

Daily call limit (Usage/llm_quota_gate.py, about lines 130 and 168): when its storage is down it raises a plain HTTPException 503. _bound_provider_invocation_exception in Chat/chat_service.py turns that into provider_unavailable, so on a first round the caller gets 502 and the provider gets a health failure. Five in a row open its breaker for everyone.

Token settlement for non-streaming chat (Chat/completion_execution.py, _run_chat_non_stream_branch, and Chat/tool_execution_service.py):
- Settlement runs after the outbox drain and the persona save, outside the try that settles on failure. An error or cancellation there commits 0 to the Resource Governor and nothing to billing.
- An error after settlement (409 unverified_history_result, 502 invalid media analysis) settles the Resource Governor but not billing.
- When a request is cancelled during a tool continuation and the provider still finishes, that round's tokens are not recorded.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 With the daily limit store down, a first chat round answers 503 naming our own limit check and records no provider failure
- [ ] #2 An error or cancellation after a completed round settles its tokens exactly once with the Resource Governor and billing, up to the end of _run_chat_non_stream_branch
- [ ] #3 Tokens of a continuation that finishes after the caller cancelled are recorded once
- [ ] #4 Each case has a test that fails on the old code
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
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
