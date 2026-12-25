---
id: TASK-16026
title: Agentic provider embeddings read the ConfigParser as a dict and always fall
  back to hash
status: Done
labels:
- rag
- bug
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
agentic_execution.py (the agentic_use_provider_embeddings_within path, ~line 752) loads load_comprehensive_config(), which returns a configparser.ConfigParser, then passes it to _embedding_provider_from_config / _effective_embedding_model_id / _embedding_config_snapshot, which call app_config.get("EMBEDDING_CONFIG"). ConfigParser.get needs a section and an option, so this raises TypeError, which the surrounding except tuple catches: provider embeddings silently degrade to the hash fallback whenever the option is on. Every other module reads tldw_Server_API.app.core.config.settings["EMBEDDING_CONFIG"] (a dict). About 15 tests in tests/RAG_NEW/unit (test_agentic_execution.py, test_agentic_chunker_sanitizers.py) stub load_comprehensive_config with a plain dict and so hide it; in a mixed run those dict stubs also break AuthNZ reset_singletons teardown (TASK-13400 leak: shutdown_audit_service reloads config while the stub is still patched). Found while fixing dev failures on fix/dev-failing-tests-20261203.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 With a real load_comprehensive_config() (no stub), turning on agentic_use_provider_embeddings_within reaches the provider embedding call instead of the hash fallback; a test proves it without a dict stub of the loader
- [x] #2 agentic_execution reads EMBEDDING_CONFIG from the same source as the rest of the app (core.config.settings), honouring the embedding_model fallback other readers use when default_model_id is absent
- [x] #3 The agentic tests patch that source, not load_comprehensive_config, so RAG_NEW agentic tests no longer error in AuthNZ teardown when run in one worker with authnz_full_fixtures tests
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
tool_loop now calls Embeddings_Create.get_embedding_config(), as HyDE does. It reads core.config.settings["EMBEDDING_CONFIG"] and builds default_model_id from embedding_provider:embedding_model. ImportError joins the setup block's degrade list.
Checked: with a credential runtime, the secret-scrubbed snapshot drops api_key from pydantic model specs, but create_embeddings_batch then takes the credentials_resolved branches, which read only the overrides.
Limitation, documented in Docs/Product/Completed/Agentic_Chunking.md: agentic_provider_embedding_model_id must name the configured model or one of get_embedding_config's built-in Hugging Face models. Any other id degrades to hash vectors, as every id did before.
Tests: the 13 loader stubs in test_agentic_execution.py and test_agentic_chunker_sanitizers.py patch get_embedding_config with its real return shape. test_agentic_chunker.py drops its loader stub. test_rag_config_toggles.py is left alone (a different module).
Bandit: not installed in this environment; skipped. The change adds one import and one except entry.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Agentic provider embeddings were always falling back to hash vectors: the ConfigParser was read as a dict, and the resulting TypeError was caught. They now reach the configured provider.
Evidence:
- A new test on the real settings (no config stub) is red before the fix and red again when the old loader is seeded back.
- RAG_NEW agentic unit + agentic API + HyDE: 138 passed, 1 skipped.
- AC #3: test_setup_self_verify plus the three agentic files, run serially with the TASK-13400 teardown guards reverted, went from 19 teardown errors to 0.
- Ratchets: 22 passed. test_quality_triage --enforce and precommit_lite are clean.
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
