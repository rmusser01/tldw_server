# Outbound policy test patch lifetime — Task179

Task: TASK-13260.278.18.83.179. Source scope: `tldw_Server_API/tests/Web_Scraping/test_outbound_policy.py` only.

The once-consumed original macOS Python 3.13 integrations job 144556000952 reports nine outbound-policy **ERROR** cases, including the environment-precedence and both loader-failure sentinel cases. The first two retained public traces are pytest-asyncio finalizer → global AuthNZ `reset_singletons` → audit shutdown → cold `LazySettings` → `load_settings`, while the owning outbound test's narrow `load_comprehensive_config` patch is still active. There is no established independent environment-precedence assertion failure. Original results remain unchanged; no logs or artifacts are fetched again.

The repair confines each browser-admission config test's existing patches to a lexical `monkeypatch.context()`. Original stubs, assertions, decorators, parameter values and fail-closed/sentinel behavior remain intact. Production resolver and audit cleanup reads remain intact. TASK-13400 records the same cross-test AuthNZ teardown lifetime pattern and is precedent, not an existing fix for these cases.

ADR check: **ADR required: no.** This is ownership of existing pytest patches, with no new durable architecture, configuration/security contract or production cleanup rule. [ADR-059](../ADR/059-backlog-py-task-editor-cutover.md) governs canonical task edits; the existing Task13400 repair informs the lifecycle boundary.

## Stage 1: Associate and preflight
**Goal**: Confirm task association, baseline, source dependencies and safe local scope before runtime.
**Success Criteria**: Canonical child task created after duplicate checks; only private empty environment/config selections; strict precollection SDK/app-main/model import refusal; no real audit/app/database/service/ResourceManager startup.
**Tests**: Source-only import inspection and immutable baseline capture. Full module may execute only if the guard permits its actual imports without restricted startup.
**Status**: Complete

## Stage 2: Reproduce the owning patch lifetime
**Goal**: Demonstrate actual existing test bodies leaving patches active in an outer pytest fixture finalizer.
**Success Criteria**: Genuine deterministic RED before the source fix, including successful resolver calls and assertion exceptions; the finalizer checks restored loader identity and environment without invoking audit or loading settings.
**Tests**: New committed lifetime controls call actual existing test functions; real pytest fixture dependency ordering retains owned cleanup even when the finalizer fails.
**Status**: Complete

## Stage 3: Bound the existing patches
**Goal**: Restore patches before the owning test body returns or raises.
**Success Criteria**: Lexical contexts only in the eight existing browser-admission config test functions; all original cases, narrow stubs and verdicts preserved. Lower policy/robots bodies and all production sources remain byte-identical.
**Tests**: Guarded local affected scope and lifetime controls; setup refusals reported separately, never as GREEN. No added deadlines, skips, xfails, environment warming or production stubs.
**Status**: Complete

## Stage 4: Verify and freeze for independent review
**Goal**: Produce a bounded, reviewable candidate with honest limits.
**Success Criteria**: Baseline/current syntax, Ruff, Black and raw Bandit compared; no new medium/high findings or suppressions; original assertion/decorator/parameter/stub and byte-inverse checks; source/plan/task hashes frozen for root review before Git publication.
**Tests**: Static checks and permitted local tests only. Real global AuthNZ teardown and the full hosted integrations owner remain **OPEN** until standard new-head hosted execution.
**Status**: In Progress

### Candidate verification, 2026-12-04

- Baseline is the unchanged frozen `5ed9317ce0a8b82dd20a65cf2ecff777718ca963` test source, SHA256 `11647e4182512cb222208658ced2edb22d28057d524a9817da1dcd92eb6d221a`. The local source correction is only eight lexical context wrappers plus committed actual-body lifetime controls and their `os` import.
- Genuine pre-fix RED: nine loader-patching bodies × success/assertion-error paths produced **18 call-phase passes and 18 teardown errors**, 18 other cases deselected, 0.20s, natural exit 1. Each outer finalizer detected the actual loader patch still present before the shared `monkeypatch` fixture undid it. Exception controls invoke the real resolver before raising the owned assertion; they do not simulate audit success.
- Corrected guarded local selection: **29 PASS, 7 DESELECTED**, natural exit 0, 0.16s; after the sole new-block formatting adjustment, warning-visible final execution was **29 PASS, 7 DESELECTED**, 0.10s, exit 0. This is all 11 original config cases and 18 new lifetime controls. Collection separately confirmed all 36 module cases, without executing the held cases.
- The seven unexecuted identities are `test_web_outbound_policy_sync_denies_provider_request`, `test_web_outbound_policy_sync_emits_decision_metric`, `test_web_outbound_policy_compat_allows_when_robots_fetch_errors`, `test_web_outbound_policy_strict_blocks_when_robots_fetch_errors`, `test_web_outbound_policy_strict_blocks_when_robots_endpoint_returns_5xx`, `test_web_outbound_policy_reuses_existing_egress_decision_for_robots_check`, and `test_web_outbound_policy_blocks_internal_robots_check_errors_and_sanitizes_log`. Their source imports `Metrics`, which imports telemetry; this scope is source-held under the SDK restriction, not skipped or changed in the module.
- Local profile: APPENV Python 3.12.13 and the existing approved dependency overlay; `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`, `PYTHONDONTWRITEBYTECODE=1`, `--noconftest`, exact Web_Scraping `--confcutdir`, explicit `pytest_asyncio.plugin`/`pytest_timeout`/`no:cacheprovider`, unchanged **300 seconds/thread** per-case cap, offline flags, Docker autostart/heavy startup disabled, private existing empty exclusive env/config files, and a precollection `BaseException` guard refusing SDK/instrumentation, app-main, services, database, AuthNZ/audit, Metrics, ResourceManager and model imports. The guard did not fire in the selected scope. The one warning is existing `PytestConfigWarning: Unknown config option: plugins`; it is disclosed, not suppressed by a source change.
- APPENV baseline/current syntax: PASS. Static-venv Ruff baseline/current: PASS. Black 120: the entire changed prefix (original config functions plus new controls) is clean; whole-file baseline/current checks both report the same inherited formatting differences in the byte-identical lower policy/robots tail. No whole-file Black-clean claim.
- Raw unsuppressed Bandit: baseline **42 B101 LOW** findings; candidate **44 B101 LOW** findings (two additional lifetime assertions), **zero MEDIUM/HIGH findings and zero scan errors**. No suppressions.
- Inverse proof: removing only the new import/control block and eight wrappers reconstructs the entire baseline byte for byte at the SHA above. All 15 original function ASTs match after removing only wrappers; all **42 original assertion ASTs**, every original decorator/parameter/stub and the lower policy/robots bytes are exact. No production/config/audit/CI/budget source was edited.

Stage 4 is ready for root's independent actual/index review; task status stays In Progress. **Real global AuthNZ teardown, full module execution and standard new-head hosted integrations qualification remain OPEN.** The deterministic local result establishes patch ownership only. No old hosted error is relabeled; no logs/artifacts were refetched and no Git/index/ref or network mutation occurred.

Private evidence: `/private/tmp/task179-outbound-lifetime.s9Wwfl/` contains the immutable baseline, RED/GREEN/collection outputs, guarded runner and raw baseline/current Bandit reports. The frozen candidate manifest in that directory binds the source, this plan and the official canonical task.

### Reviewed publication and fresh hosted qualification

2026-12-04: independent actual and final INDEX review CLEAR, configured cached checks PASS, normal commit/push fcab5ada443c03e904d366677ff4676461fe6624 on PR4264 verified. Exact three-file reviewed/committed patch:28914bytes, SHA2560e68419d39c81ca7766f373a93adb75ed7381ad825e866441e2de8af1d134dc1. Fresh full CI run [47438334852](https://github.com/rmusser01/tldw_server/actions/runs/47438334852) is exact-fcab/workflow_dispatch/attempt1/ci.yml, retaining all six OS/Python owners and1210 native jobs with original limits. Its first11-job census:1running8queued2skip, zero actual native executions qualified. Real global AuthNZ teardown, full module/owner and overall qualification remain OPEN. No old-head result substitutes for this run; no CI retry, description update or merge occurred.
