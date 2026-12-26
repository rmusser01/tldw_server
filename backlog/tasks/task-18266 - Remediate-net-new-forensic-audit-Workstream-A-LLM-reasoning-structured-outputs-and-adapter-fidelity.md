---
id: TASK-18266
title: 'Remediate net-new forensic audit Workstream A: LLM reasoning, structured outputs,
  and adapter fidelity'
status: Done
labels:
- audit
- llm
- bugfix
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remediate net-new P0/P1/P2 LLM model fidelity findings off origin/dev (skipping mlx_provider #5184 and zai_adapter #5366): preserve top-level reasoning/sampling fields in ChatCompletionRequest/chat_service, advertise supports_json_schema across capable adapters, deep-merge Google generationConfig and separate thought parts, support Anthropic thinking streaming/non-streaming/replay and 8192 fallback max_tokens, fix OpenAI o1/o3/o4/gpt-5 param mapping and commercial_model_defaults blank max_tokens cap, cast Qwen/Google/Mistral numeric config defaults, fix DeepSeek/tool-continue/moderation-stream/messages/history/local/RAG-web_fallback/Kokoro/Qwen2Audio degradations, with red-first regression tests. ADR check: ADR required: no — bug fixes and contract alignment within existing provider/chat architecture (ADR-025).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Top-level reasoning/sampling fields preserved through /api/v1/chat/completions and OpenAI o1/o3/o4/gpt-5 payloads valid
- [x] #2 Native json_schema structured output negotiated without silent downgrade for capable adapters
- [x] #3 Google, Anthropic, Qwen, Mistral, Moonshot, DeepSeek, local, moderation, messages, history, web_fallback, Kokoro, and Qwen2Audio degradations fixed
- [x] #4 Red-first unit/integration regression tests passing with 0 new ruff/mypy/bandit findings
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Remediated net-new LLM reasoning, structured outputs (json_schema), Google/Anthropic/OpenAI/Qwen/Mistral/Moonshot/DeepSeek/local/moderation/messages/history/RAG-web_fallback/Kokoro/Qwen2Audio degradations off origin/dev (skipping PR #5184 mlx_provider and PR #5366 zai_adapter). Verified 54/54 new regression tests (test_forensic_audit_llm_fidelity.py), 741/741 Moderation, 243/243 Chat/LLM/RAG/Anthropic-messages, 0 new ruff/mypy/bandit findings.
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
