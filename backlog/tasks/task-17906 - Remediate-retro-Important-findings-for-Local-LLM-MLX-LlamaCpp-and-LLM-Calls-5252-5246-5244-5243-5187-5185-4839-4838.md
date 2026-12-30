---
id: TASK-17906
title: 'Remediate retro Important findings for Local LLM, MLX, LlamaCpp, and LLM Calls
  (#5252 #5246 #5244 #5243 #5187 #5185 #4839 #4838)'
status: Done
labels:
- retro-remediation
- local-llm
- llm-calls
- mlx
- llamacpp
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remediate 17 live retroactive code-review Important findings across 8 Local LLM, MLX, LlamaCpp, and LLM Calls PRs (#5252, #5246, #5244, #5243, #5187, #5185, #4839, #4838). ADR required: no (targeted bugfixes, security hardening, and regression tests preserving existing architecture).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Huggingface_Handler.unload_model fallback also evicts disappeared CWD-relative paths under allowed_paths/models_dir (#5252)
- [x] #2 llamacpp_profile_store._writer narrows lock OSError catch, supervisor avoids post-start runner orphan on 404/409 and avoids stale pre-read enabled TOCTOU guards (#5246)
- [x] #3 MLX catalog honors MLX_MODEL_PATH precedence over config.txt and validates placeholders/empty tokens (#5244)
- [x] #4 llamacpp_config_service.validate_binary executes resolved path, decodes output lossily, bounds probe output/process-group timeout, and handles OSError/RuntimeError cleanly (#5243)
- [x] #5 Anthropic cache_intents respects existing cache_control breakpoints (total <= 4) and Anthropic TTL ordering (1h never after 5m) (#5187)
- [x] #6 anthropic_messages._merge_stream_usage accepts nullable None token values and post-finish non-empty choices still validate usage (#5185)
- [x] #7 test_media_diagnostic_privacy.py covers all 4 redacted raw-error branches in Chat/persistence_service.py (#4839)
- [x] #8 LLM_Calls/bounded_daemon.py _drain_owned_task shields AnyIO CancelScope to avoid event-loop busy-spin (#4838)
- [x] #9 All targeted unit tests, ruff/mypy ratchets, suppression guard, Bandit, and pre-push code review pass
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Pre-push review (825ab645) fixed all 3 Important + 3 Minor items: anthropic_messages.py:806 nullable-usage break guard, provider_config_resolution.py + service_capabilities.py empty-comma-token and PLACEHOLDER parity, llamacpp_config_service.py NUL-byte ValueError + probe finally cleanup, llamacpp_supervisor_service.py snapshot cleanup + redundant update removal, strengthened regression tests (131/131 pytest passed).
Neon review fixes: parameterized first_env_provider_value with validator so _first_env_provider_api_key and _first_env_provider_model_value delegate without extra os.getenv reads (env_read_ratchet <=2), filtered placeholder tokens from mixed comma-delimited lists in valid_provider_model_value (+test), moved Path(candidate).expanduser() inside _resolve_for_compare guard, closed unstarted stdout/stderr pipes in _probe_binary finally, asserted worker completion in AnyIO drain test. Verified 9 passed, env_read_ratchet, guard=0, ruff=0, TQT=None.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Remediated 17 Important retro findings across 8 Local LLM, MLX, LlamaCpp, and LLM Calls PRs (#5252, #5246, #5244, #5243, #5187, #5185, #4839, #4838). ADR required: no. Verified: 78+ targeted pytest passed (48 new/privacy/cache + 30 llamacpp admin config + existing HF/anthropic/store suites), ruff/mypy ratchets 0 new, suppression guard pass, Bandit 0 new on changed lines, openai_stream_to_anthropic <= 364.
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
