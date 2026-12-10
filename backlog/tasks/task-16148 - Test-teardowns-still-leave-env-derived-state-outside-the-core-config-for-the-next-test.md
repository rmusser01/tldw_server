---
id: TASK-16148
title: Test teardowns still leave env-derived state outside the core config for the
  next test
status: To Do
labels:
- authnz
- tests
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-15687 made the root suite clear the core config cache and the AuthNZ settings after each test's teardown (tests/_plugins/settings_cache_teardown.py), so a test's environment patches can no longer be cached into the core config for the next test. Env-derived state outside those two caches still survives: (1) the AuthNZ reset_singletons teardown rebuilds the stripped app's middleware stack under the test's patched env (tests/AuthNZ/conftest.py, build_middleware_stack), and CSRFTokenManager.__init__ stores get_settings(), so SESSION_COOKIE_SECURE/SAMESITE keep that env until the next rebuild; (2) close_all_chacha_db_instances in the same teardown calls get_chacha_runtime(), which creates a runtime from MAX_CACHED_CHACHA_DB_INSTANCES and CHACHA_* when the slot is empty, and in the session-wide fixture order that runtime survives into the next test; (3) lru_caches of env or config that clear_config_cache never drops: Ingestion_Media_Processing/visual_ingestion.py, Usage/audio_quota.py, LLM_Calls/gateway.py, Moderation/gateway_hooks.py, endpoints/chat.py, API_Deps/prompt_studio_deps.py, AuthNZ/repos/telegram_runtime_repo.py. Each fix needs an app change or a teardown-order change. Found by the TASK-15687 whole-branch review.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The reset_singletons teardown builds no middleware or runtime object under the test's patched env (for example middleware_stack = None so Starlette builds it on the next request, and no runtime is created while closing), proven by an ordered test that fails before the change
- [ ] #2 Each listed lru_cache is either cleared by the suite's teardown clear or shown not to read the environment, with a test per cache that is cleared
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
