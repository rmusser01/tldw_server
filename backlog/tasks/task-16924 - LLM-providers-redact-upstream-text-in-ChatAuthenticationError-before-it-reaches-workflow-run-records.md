---
id: TASK-16924
title: 'LLM providers: redact upstream text in ChatAuthenticationError before it reaches
  workflow run records'
status: Done
labels:
- llm
- security
- workflows
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the TASK-16535.29 whole-branch review (#5842). The Google, Mistral and Qwen adapters put the provider's raw upstream error text into ChatAuthenticationError, while the OpenAI-family adapters sanitize theirs and DeepSeek redacts secrets. A workflow step's raised error is stored in the step error, the run's status reason, the run events and the completion webhook. That was already true for the llm step; since TASK-16535.29 it is also true for translate, image describe, the nlp, bibliography and content-generation steps, character chat, parallel and subtitle translate. An upstream message that echoes part of a key or other account detail would land in those records. The fix belongs in the provider layer, not in each workflow adapter.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Google, Mistral, Qwen and DeepSeek report an upstream 401 as the fixed ChatAuthenticationError, with no upstream text in the message (amended: they already did; their own normalize_error bodies had been unreachable since f8f10bde54, 2026-07-18, behind an early return to the shared policy, so the fix deletes the dead code)
- [x] #2 A test per adapter shows a 401 whose URL, body and exception text hold key-like strings comes back from both normalize_error and _raise_sanitized_provider_failure with none of them, and fails when an old body is restored
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Premise false: the four overrides delegated to the shared bounded policy before any of their own code ran. #5961 deletes them (and DeepSeek's constant and imports used only by them) and adds test_a_rejected_key_is_reported_without_upstream_text, parametrized over the four. It passed on dev before the deletion; with Google's early return removed it fails with the raw upstream text.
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
