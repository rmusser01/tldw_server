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
Addressed all Opus /requesting-code-review findings (1 Critical, 3 Important, 9 Minor): gated reasoning/thinking/sampling fields by provider get_allowed_fields and OpenAI model support, moved non-OpenAI keys out of shared build_openai_chat_payload, switched Gemini structured schema to responseJsonSchema, bounded client reasoning_details, removed invalid reasoning key on OpenAI/Groq, bumped Anthropic thinking fallback max_tokens to max(8192, budget+1024), deduplicated OpenAI/Anthropic normalization, fixed /v1/messages interleaved thinking and redacted_thinking streaming, tightened web_fallback ASCII cap to max_tokens*3, buffered citations_delta during moderation holdback, stopped Qwen config max_completion_tokens from overriding caller max_tokens, and preserved temperature on gpt-5-chat-latest and gpt-5.1+/5.2+ when reasoning_effort is omitted or none.
Code review follow-up: routed QWEN2AUDIO_MAX_NEW_TOKENS through core/config_sections/stt.py and documented in Docs/Operations/Env_Vars.md + Docs/Published/Env_Vars.md; closed dict-key/key-count size-cap bypass in ChatCompletionAssistantMessageParam.validate_reasoning_details_bounds; restricted PROVIDER_EXTENSIONS to fields actually forwarded by each adapter; kept tiktoken truncation inside max_tokens without falling through to ASCII heuristic; added supports_json_schema=True for gemini-2.5-pro/flash, mistral-large-latest, and gpt-5.1/5.2/5-chat-latest; omitted empty text blocks and unsigned thinking blocks in AnthropicAdapter._build_payload; added regression tests. Verified: 81 passed (test_forensic_audit_llm_fidelity.py), guard=0, ruff=28/0, TQT=None, Audio_Transcription_Lib reads=9<=9, QWEN2AUDIO_MAX_NEW_TOKENS documented.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Remediated net-new LLM reasoning, structured outputs (json_schema), and adapter fidelity issues off origin/dev (skipping PR #5184 mlx_provider and PR #5366 zai_adapter), plus all Opus code review findings. Verified with -p no:randomly: 75/75 new tests (test_forensic_audit_llm_fidelity.py), 541/541 LLM_Calls, 797/797 Chat unit, 905/905 Moderation+RAG+retained_thinking, 1517/1517 TTS+Audio unit, guard=0, ruff=0 new, mypy=0 new, Bandit=0 findings. Note: new optional ChatCompletionRequest fields update OpenAPI schema; dev fingerprint intentionally preserved per repo policy.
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
