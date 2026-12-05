# Task113 Voice moderation static-guard follow-up

Existing task: TASK-13260.278.18.83.113, reopened only for this test follow-up. Preserve its prior functional completion, AC/DoD and historical results. The completed original implementer plan remains removed; this uniquely named plan covers only the current static guard.

Root bound Nativefcab run47438334852/attempt1, Ubuntu3.13 gap-verified-7 job145413516924/runner1000990109 before one consumed log (210728 bytes/2807 lines, SHA2567541c03758068a9a3f4f01a14058956bf8c1b8beb1aa1d9b91f81f6ea7d9633a). Actual2FAIL/1505PASS/2462warnings/257.92s. No log/artifact refetch.

Both existing failing module cases in test_voice_assistant_calls_name_their_surface select only bare chat_api_call_async calls. Current router/parser instead import canonical gateway as llm_gateway and call its perform_chat_api_call_async attribute with the literal voice.assistant. GatewayCall.surface consumes that trusted kwarg and excludes it from the adapter request. No production bug is observed.

Ownership is only tests/Moderation/surfaces/test_voice_moderation.py, this plan and official Task113. No production, provider/moderation policy, original runtime assertion, marker, fixture, budget or admission change. Task155/67/177/127/115 remain untouched. No whole-module Audio/Gateway/SDK import locally; only fixed actual-test AST extraction with strict precollection/child app/SDK/model/DB/provider refusal. No fake SDK, service/model/browser/network/FFI/DB/provider start, Git or CI mutation.

ADR check: **ADR required: no new decision.** [ADR-025](../ADR/025-llm-provider-adapter-routing-and-overrides.md) and TASK-13950.27 govern the existing canonical gateway and surface label. TASK-13950.193 revival/removal policy and accepted ADR rationale remain unchanged. This corrects a static-test selector after the already published bounded Task113 repair.

## Stage 1: Source and task association
**Goal:** Prove current caller shape and trusted surface, retaining historical task boundaries.
**Success Criteria:** Official search/read/update of existing113 before edits; original test/router/parser/Gateway/ADR fingerprints captured; zero selected legacy calls explains the actual failure.
**Tests:** Source-only caller-to-GatewayCall trace; no imports or replayed hosted evidence.
**Status:** Complete

## Stage 2: Genuine actual-body RED and permitted controls
**Goal:** Execute the actual static guard without the module's unsafe imports.
**Success Criteria:** Both actual module cases fail at the original nonempty assertion before repair; fixed extracted definitions execute under fatal precollection app/SDK/model/DB/provider/child/native/network guards. Negative copies exercise missing, wrong and dynamic labels, empty coverage, inappropriate lookalikes and retained legacy coverage.
**Tests:** Private AST-derived test module, noconftest/no plugin autoload/private basetemp, original300/thread budget. No original runtime integration is claimed.
**Status:** Complete

## Stage 3: Minimal selector correction
**Goal:** Cover the actual canonical attribute call and retain legacy bare-call checks.
**Success Criteria:** Nonempty inventory and literal voice.assistant assertion remain; recognized lookalike callers cannot supply false canonical coverage. All other moderation/surface/security assertions and production files remain exact.
**Tests:** Same actual-body cases plus complete permitted rejection/legacy controls; genuine RED then GREEN.
**Status:** Complete

## Stage 4: Verification and frozen review handoff
**Goal:** Freeze actual source/evidence for root independent actual/index review.
**Success Criteria:** Full affected permitted AST scope, exact inverse of unrelated definitions/assertions/markers/imports, source fingerprints, scoped syntax/Ruff/Black/Bandit comparison, canonical task and plan links. No new suppression, skip, baseline or timeout growth.
**Tests:** Existing APPENV pure extraction and primary static environment only; new native/full Moderation owner qualification is root-owned and remains open.
**Status:** In Progress

Local verification is complete and the actual candidate is frozen for independent review. Stage 4 remains open for root's actual/index review and publication disposition.

| Checkpoint | Observed result | Bound |
| --- | --- | --- |
| Original extracted guard, before source repair or controls | 2 failed, 0.07s, natural exit 1 | Both actual module cases fail at the original nonempty assertion. |
| New rejection/legacy controls, original guard unchanged | 2 failed, 14 passed, 0.29s, natural exit 1 | The same two original cases fail. |
| Terminal-name selector alone | 2 failed, 14 passed, 0.19s, natural exit 1 | Only the two inappropriate lookalike controls fail, requiring the qualified-caller assertion. |
| Final formatted guard and all permitted controls | 16 passed, 0.24s, natural exit 0 | The same original 2 cases and 14 new controls; overlapping checkpoints are never added. |

The final two actual function definitions are extracted by AST into a private test module, with exact AST equality checked before execution. Python runs with `-S`; the import/audit guard precedes pytest import and collection. Four intentional boundary self-checks refuse app.main, SDK, DB and instrumentation imports. The actual cohort then has zero unexpected forbidden import attempts and no forbidden loaded modules. A fatal audit boundary denies child process, socket and native-library starts. `--noconftest`, disabled plugin autoload/cache, private basetemp and the original 300-second/thread timeout apply. The original heavy module is never imported or collected; production source copies are parsed only. The temporary `_APP_ROOT` patch is lexical and restored before fixture teardown.

Whole-file AST and byte inverse checks pass after removing only the new control and restoring the original guard. Both original guard assertions remain exact; all 22 other original definitions, imports, markers, fixtures and runtime assertions remain exact. The original file's 42 assertions become 44, with no suppression or budget change. Router, parser, gateway and ADR-025 fingerprints are unchanged.

Scoped syntax and changed-definition Black (120 columns) checks pass. Ruff reports the same inherited I001 in an untouched runtime test import block, with no new diagnostic. Bandit reports 42 to 44 LOW B101 assertion findings, zero medium/high findings and zero errors; no suppression is added. Whole-file Ruff clean and whole-module runtime execution are not claimed. Private receipts and the final manifest are retained under `/private/tmp/task113-voice-surface-guard.Zcsdcv/`; the test source SHA256 is `97e6a0df6192e852ba1374cf8bc1e3b1007eadd4a6d51714c2a8eed048c6f377`.

Actual root original2FAIL remains failure history. Prior Task11323/81 controlled-service and quality results stay historical, not rerun or added to this static cohort. Passing AST controls cannot establish runtime hook registration, actual providers/models, moderation integration, native platform, full Voice/full CI or release acceptance.
