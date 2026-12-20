---
id: TASK-16924
title: 'LLM providers: redact upstream text in ChatAuthenticationError before it reaches
  workflow run records'
status: To Do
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
- [ ] #1 Google, Mistral and Qwen build ChatAuthenticationError with a fixed or sanitized message, as the OpenAI-family adapters do, and keep any upstream detail out of the exception message
- [ ] #2 A test per adapter shows an upstream 401 body containing a key-like string does not appear in the raised error's message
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
