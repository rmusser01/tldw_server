# Controlled journey streaming receipts — TASK-13260.278.18.83.133

The first executed PostgreSQL cell at frozen application `5ed9317ce0` completed both original browser journeys and their evidence checks, then failed the diagnostic provider audit. Its closed histogram contains exactly two owned Rowan facts calls, both streaming. The observer incorrectly expected a nonstreaming QA call plus a streaming Chat call. The frozen Knowledge QA feature flag defaults to streaming; the original journey leaves that default intact. This repairs that temporary observer contract, with no application or journey change.

The closed capsule remains `qualified=false` and `pytestExit=1`. The engine readback phase did not execute. Passing browser assertions do not qualify the complete PostgreSQL cell, the SQLite counterpart, UAT390/391, the four-cell matrix or release acceptance. Earlier failures and the previously observed Jobs deadlock retain their documented uncertainty.

ADR assessment: no new durable rule. The existing provider and accounting contracts in ADR-025/067 and tracking contracts ADR-059/084 govern. No accepted ADR rationale changes.

## Stage 1: Source and causal reproduction
**Goal**: Bind the failure and reproduce the erroneous observer expectation with actual configured matcher results.
**Success Criteria**: One original artifact read has matching independent ZIP digest; frozen source and original browser cases are pinned; the old helper rejects the two real configured streaming facts calls.
**Tests**: Pure actual `MockConfig`/`ResponseConfig` matching, without a server, socket, browser, model or dependency install.
**Status**: Complete

## Stage 2: Correct the strict observation
**Goal**: Require two explicitly streaming owned facts operations.
**Success Criteria**: Preserve exact required chat counts, optional supported-answer matching, configured embedding separation and all foreign/default/error/unknown refusals. Reject nonstreaming, missing, duplicate and invalid-typed stream values. Keep other chat operations nonstreaming.
**Tests**: Exact hosted histogram regression and parametrized wrong-stream controls through the existing real configuration matcher.
**Status**: Complete

## Stage 3: Verification and independent review
**Goal**: Qualify the bounded source correction without claiming native outcomes.
**Success Criteria**: Complete pure driver suite passes, original workflow and application/journey bytes stay exact, AST inverse retains unrelated code and assertions, scoped syntax/Ruff/Black/Bandit evidence and independent actual review are recorded.
**Tests**: Full existing pure driver test module, meaningful negative controls, source/AST comparison and scoped static/security checks.
**Status**: Complete

## Stage 4: Reviewed publication and actual replacement qualification
**Goal**: Publish the causal change on the existing temporary branch and verify actual cell outcomes.
**Success Criteria**: Exact index review, cached hooks, normal commit and exact-lease publication; only this changed diagnostic owner is newly admitted. Full engine readback, original browser assertions, official fixture teardown and graceful process cleanup must actually pass before the cell qualifies. Preserve original timeouts and no-retry policy.
**Tests**: Actual immutable-head/run/event/attempt/workflow/job/runner/step bindings and a single read of each new closed capsule.
**Status**: In Progress

Evidence: run `47257923250`, job `144789833429`, diagnostic `fd92dfafab77b4276946c62f03106b8814a07f1e`, push attempt1, PostgreSQL single-user. Artifact `15810812136`, ZIP1,519 bytes/SHA256 `3937f2729ce2a8dc271c324c7baa1cddb7107e30230c774315a01b7de4f05f39`; JSON3,319 bytes/SHA256 `6c0c306f5d00133a494b5e2cbb5e346c7281b52b1eae38fd8102fabaac57e733`. Read once in root RAM; never refetch. `sourceCleanBefore/After=true`; official PG `adminFailures=0`, `dropCalls=1`, `dropReturned=1`; all owned process groups gone without escalation. The failure phase is `provider-validation`, with no provider errors, foreign models or unknown endpoints.

Local verification: the first command omitted the existing mock-server source root from PYTHONPATH and failed at import; this is not causal RED. With that existing source directory available and no installation, the actual configured two-streaming-facts matcher control fails the original helper's exact ValueError:1FAIL/3warnings/1.22s/natural1. After the two-line observer correction and source-backed fixture inputs, the full pure module passes106cases/3warnings/6.42s/natural0, with no skipped, failed or deselected cases. These tests start no listener, browser, model, application runtime or hosted service.

Initial added raw-input controls exposed that the unchanged callback intentionally normalizes raw request stream flags to booleans: four truthy raw-input controls therefore failed in the first full trial (102PASS/4FAIL). Reassessment preserved that callback and matcher behavior. Real configuration controls now reject each actual nonstreaming facts request; separate malformed serialized-receipt controls reject invalid flag types after genuine matching. No API or callback normalization was changed. Reinstating the old mixed-stream receipt condition in RAM makes the three focused positive/nonstream controls fail naturally:3FAIL/3warnings/1.83s/natural1. These overlap the106cases and are not additional native or application passes.

Python3.12 syntax passes; touched Ruff and Black checks pass. Raw Bandit with inherited suppressions exposed remains unchanged on the helper:1LOW B404+2LOW B603; tests baseline1LOW B404+53LOW B101+3LOW B603, current1LOW B404+55LOW B101+3LOW B603. No MEDIUM/HIGH/errors or new subprocess findings. The two new LOW B101 entries are real test assertions; no suppression was added. Fixed shell-free owned Git/node/process boundaries are unchanged.

Whole helper bytes invert exactly to fd92 after restoring only the facts-stream condition/error text. Whole original test AST inverts exactly after removing three new test functions and restoring only three existing stream-input literals. All53original assertion nodes remain, current55. Eight original workflow/application/journey/config files are byte-exact to their frozen sources; the original workflow SHA remains63573adf9c394f4edc8654455596d8cb3aa37a36f9b39584d49987006dfbc853.

Independent ACTUAL SOURCE/SECURITY review is CLEAR by `/root/remaining_uat_record_audit` on helper07964dd3ee13547e272fa7528b58bdc9a598adcc6fc8141763e9497d6d1deb31 and tests796b820a658bd1d52dc21577bd40991ec534ef0f130efd3d8dd6a8166dff19e9. The reviewer read the actual predicate, unchanged matcher endpoint identity/return/error/boolean-normalization behavior, new controls, connected frozen QA/Chat paths, and the five-file record/plan freeze. Existing subprocess boundaries and raw LOW findings were reviewed; no new security-path change or suppression. The reviewer did not rerun tests or reread logs/artifacts and did not claim supplied verification as their own execution. Final index binding, publication and actual replacement engine/full-cell qualification remain pending.
