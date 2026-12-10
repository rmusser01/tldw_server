---
id: TASK-15687
title: AuthNZ tests leak stubs and settings into later tests in the same process
status: Done
labels:
- authnz
- tests
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found while verifying the account lock (TASK-15679, PR #3664). Several AuthNZ tests change process-wide state and do not restore it, so a test that passes alone fails when it runs after them. Two were fixed in that PR (test_auth_integration_flow_extended.py and test_forgot_password_flow_integration.py assigned stub modules and an always-true is_postgres_backend without restoring them, which made later MFA sign-ins skip the second factor and sent SQLite reset-password requests down the PostgreSQL path). These remain.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 tests/AuthNZ_Postgres/test_auth_enhanced_mfa.py no longer leaves stub mfa_service and email_service modules in sys.modules after its tests
- [x] #2 A test's environment patch cannot be cached into the core config for the next test: monkeypatch is set up before the root autouse fixtures (through _offline_provider_model_inventory) and so is undone after them, and any teardown that reads settings after clear_config_cache reloads them under the patched environment. Shown by tests/AuthNZ/test_websocket_route_auth_matrix.py::test_sandbox_single_user_key_keeps_the_ip_allowlist[X-API-KEY] (closed 1008 because signed sandbox URLs were still on) and by a teardown FileNotFoundError after tests/AuthNZ/unit/test_initialize_mcp_secrets.py::test_authnz_initializer_does_not_create_missing_exclusive_env_file, both seen once in a single-process run of tests/AuthNZ + tests/AuthNZ_Unit + tests/AuthNZ_Federation and both passing alone
- [x] #3 The app module that reload_app_main and importlib.reload(auth) leave in sys.modules does not change later tests, or those tests stop reloading
- [x] #4 The endpoint-patch baseline for api/v1/endpoints/auth.py is tightened to what the tests now do
- [x] #5 tests/AuthNZ, tests/AuthNZ_Unit, tests/AuthNZ_Federation and tests/AuthNZ_SQLite pass together in one process, three runs in a row
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
2026-11-30: criterion 1 fixed by the burn-down server PR (TASK-15680): both stub modules of tests/AuthNZ_Postgres/test_auth_enhanced_mfa.py go in with monkeypatch.setitem and are put back.
2026-12-09, criteria 2-5, branch feat/authnz-test-leaks-15687:
#2: monkeypatch is set up first (through the plugin fixture _guard_http_client_patching) and undone last, after the root conftest's clear_config_cache; a teardown that read settings after that clear reloaded them under the patched env, and the result stayed cached into the next test. The reader in the shown failure was the AuthNZ reset_singletons teardown, which runs after the root fixtures in every item collected after a module that registers authnz_full_fixtures. tests/_plugins/settings_cache_teardown.py, registered in tests/conftest.py, clears the core config cache and the AuthNZ settings in a pytest_runtest_teardown hook wrapper, after the item's whole teardown. Shown fixed: test_websocket_route_auth_matrix.py::test_sandbox_single_user_key_keeps_the_ip_allowlist[X-API-KEY] after test_magic_link_flow_integration.py went from 1 failed to 3 passed in the reproducer (module paths, -k on the two sandbox tests). The teardown FileNotFoundError after test_initialize_mcp_secrets.py was not fixed here: it stopped reproducing at 8f7015a506, which removed that reader, and survives only as the 'failed to align USER_DATA_BASE_PATH' warning (2 times on dev and with the plugin), because the plugin stops a teardown load from being cached, not from happening. Regression test: tests/AuthNZ_Unit/test_settings_cache_teardown_plugin.py (pytester; without the plugin both caches leak, with it both read clean; the registration is pinned).
#2 scope: the criterion covers the core config; the plugin also clears the AuthNZ settings. Env-derived state outside those two caches (the middleware stack and ChaCha runtime built in the reset_singletons teardown, seven lru_caches) is filed as TASK-16148. Option B (reset_singletons setting middleware_stack = None) was dropped: alone it did not fix the reproducer, because discard_app_services and close_all_chacha_db_instances also reload config in that teardown; its cost is that the CSRF middleware rebuilt in teardown keeps the patched env until the next rebuild (TASK-16148).
#3: reload_app_main leaves no app module behind: _keep_app_main_reloads_from_leaking (tests/conftest.py) restores sys.modules after each test, pinned by Infrastructure/test_app_main_inplace_reload_guard.py and Infrastructure/test_singleton_isolation.py; the investigation ran the reloading file first and then the 16 auth-using modules of the four directories: 319 passed. importlib.reload(auth), its only call site, is removed: test_auth_integration_flow_extended.py and test_forgot_password_flow_integration.py use the current app. Residue outside the criterion: main.py's import-time side effects on a reload (logger sink, sys.path entry, stderr interceptor). The forgot-password test was vacuous at dev (its stub JWT lacked create_password_reset_token, so the route answered its generic 200 and the test minted its own token); it now asserts the mailed payload and fails when the mail step breaks.
#4: tests/lint/endpoint_monkeypatch_baseline.json api/v1/endpoints/auth.py 57/3 -> 56/0, measured with measure_endpoint_patches() after #3 (removing auth = importlib.reload(auth) made the is_postgres_backend patch countable). test_endpoint_patches_do_not_grow is red on dev for about 25 other entries; its failing id is the same before and after, and auth.py is no longer named.
#5: three combined passes of the four directories in one process at 9afa2bbd17 (-p no:randomly, file order; Docker Postgres up; the only skip in each is test_byok_runtime.py:2704, installed aiosqlite has no InterfaceError): 6288 passed, 1 skipped (2:34:51); 6288 passed, 1 skipped (2:12:31); 6287 passed, 1 failed, 1 skipped (1:55:49). The third pass's failure, AuthNZ/integration/test_postgres_runtime_schema.py::test_nonowner_profile_preserves_cold_audio_reporting[legacy-usage], is its python -c child process killed by SIGABRT (assert -6 == 0). It fails alone too, 2 in 6 runs on this branch and 1 in 10 at the base 6cea8ee366, and the child runs with its own explicit env, so it is not a leak between tests. Ruling: #5 is met -- no failure in the three passes comes from a leak between tests -- cost if wrong: an order-dependent failure could hide behind that one test, but it fails alone at the base. The flake is filed as TASK-16149. Wider run (the 25 modules that register authnz_full_fixtures; 28 files grepped) at 177640f100 and at the base: 1 failed, 286 passed each, the same failing id (Jobs/test_retry_admission_fixture_registration.py::test_jobs_selection_excludes_authnz_autouse), so the plugin adds no failure.
Definition of Done: Bandit not applicable (test-only change, nothing under app/). Docs: tests/README.md names the new plugin; no ADR or CHANGELOG entry (test-only).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
A test plugin now clears the core config cache and the AuthNZ settings after each test's teardown, so a test's environment patches can no longer be cached into the core config for the next test; the websocket test that failed in whole-directory runs passes. The only module reload no fixture undid (importlib.reload of endpoints/auth) is gone, and the forgot-password test it sat beside was made real. The auth endpoint-patch baseline is 56/0. The four AuthNZ directories pass together in one process: two clean passes, and the third's one failure is a pre-existing child-process abort that fails alone at the base too (filed as TASK-16149). Env-derived state outside the two caches is filed as TASK-16148.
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
