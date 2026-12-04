---
id: TASK-16026
title: Agentic provider embeddings read the ConfigParser as a dict and always fall
  back to hash
status: To Do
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
- [ ] #1 With a real load_comprehensive_config() (no stub), turning on agentic_use_provider_embeddings_within reaches the provider embedding call instead of the hash fallback; a test proves it without a dict stub of the loader
- [ ] #2 agentic_execution reads EMBEDDING_CONFIG from the same source as the rest of the app (core.config.settings), honouring the embedding_model fallback other readers use when default_model_id is absent
- [ ] #3 The agentic tests patch that source, not load_comprehensive_config, so RAG_NEW agentic tests no longer error in AuthNZ teardown when run in one worker with authnz_full_fixtures tests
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
