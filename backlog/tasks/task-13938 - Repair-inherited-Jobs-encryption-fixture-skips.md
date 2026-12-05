---
id: TASK-13938
title: Repair inherited Jobs encryption fixture skips
status: In Progress
created_date: 2026-10-26 02:41
labels:
- Jobs
- tests
- follow-up
references:
- TASK-13937
- tldw_Server_API/tests/Jobs/test_jobs_manager.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Separate follow-up from strict Jobs completion foundation TASK-13937. Two unchanged test_jobs_manager.py cases silently skip with a misleading crypto-backend-unavailable message because their fixture Base64 keys decode to 33 bytes rather than required32. Crypto backend is available. Repair fixtures and verify encryption acquisition/filtered key rotation in a separate PR; do not change production encryption semantics or fold this into strict extraction.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Use deterministic valid32-byte encryption keys in the two inherited fixtures, including the replacement key.
- [ ] #2 With crypto backend available, both test_acquire_decrypts_payload and test_rotate_encryption_keys_respects_filters_sqlite execute their real encryption assertions rather than skip.
- [ ] #3 Preserve legitimate unavailable-backend skips and existing production encryption/acquisition/rotation behavior.
- [ ] #4 Verify focused encryption plus affected Jobs tests, Ruff and baseline-compared test Bandit without new suppressions.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Durable diagnosis (originally validated during the 2026-10-20 foundation qualification): the crypto backend is available. The fixture literals used by test_acquire_decrypts_payload and test_rotate_encryption_keys_respects_filters_sqlite in test_jobs_manager.py are truncated to 44 Base64 characters, which decode to 33 bytes rather than the required 32. Their broad setup exception handler reports 'Crypto backend unavailable' and skips, hiding this invalid fixture input.

The 2026-11-03 full non-PG Jobs run again reports exactly those two skips; it passes 2,232 other cases. Required real PostgreSQL completion/lifecycle/admin/RLS/parity verification passes 257 cases without skips. These are current results recorded in TASK-13937 and the committed foundation implementation plan; historical /tmp paths are optional local diagnostics, not the only evidence.

Correct these fixtures and narrow their skip diagnosis in a separate follow-up, retaining all success-path encryption assertions. The strict extraction PR does not modify encryption behavior or these fixtures. Historical task TASK-13879 is now archived as TASK-13938.1; TASK-13938 is the active follow-up. Governing extraction decisions are ADR-058 and ADR-082; the archive's old ADR-078 number is historical. No new architecture decision is required for a test-fixture correction.
Current full Native/Jobs recovery now activates this EXISTING follow-up; do not create/renumber/alter archived13938.1. New D9 Jobs JUnit15924326281, once-read and digest-bound, independently observes these same two encryption cases skipped; historical backend availability is not a current hosted fact. Source crypto._get_key_from_env_var/_decode_key_b64 still strictly accepts32 decoded bytes, while all three fixture assignments in the two bodies are sliced44-char strings decoding to33. Three neighboring current real encryption tests use base64.b64encode of deterministic32-byte values. Before edits, associate the fixture-only unit with Docs/Plans/IMPLEMENTATION_PLAN_jobs_encryption_fixture_keys_native_20261205.md. Minimal design: replace ONLY three invalid fixture key expressions (key/old_key/new_key) with deterministic valid32-byte Base64, keep rotation old/new distinct, preserve every original assertion/action/skip-for-genuinely-unavailable-backend/env/admission/budget and all production bytes. Pure fixed-source controls must genuinely fail on original33-byte inputs and pass corrected keys through the ACTUAL production Base64/length decoder AST, without importing/starting crypto SDK, app, DB, network, thread or fake installed modules; include malformed/31/33-byte and equal-rotation negative controls. Do not claim actual encryption runtime or current backend availability from these controls. Required original real encryption assertions/affected hosted Jobs qualification remain OPEN until executed. Baseline/current scoped static/Bandit, independent ACTUAL/final-index and normal source publication required. ADR assessment:no new durable rule, existing strict32-byte contract and ADR058/082/059 apply, accepted rationale immutable. Original nonempty AC/DoD/history preserved; Task status starts In Progress.
Design refinement approved before source edits after independent source review: narrow ONLY the two owned tests' probe skip. Import the existing Security.crypto module, skip only when its actual declared-import capability flag crypto._HAS_CRYPTO is false, then assert crypto.encrypt_json_blob({'probe':True}) is not None with fixed failure text. An available-backend None result or exception must fail/propagate rather than skip; unavailable flag preserves the original legitimate skip reason. This is not a claim that a distribution is absent. Only key/old_key/new_key use existing base64.b64encode(A*32/A*32/B*32) pattern; all original success assertions, DB/actions/payloads/filter/dry-run inputs and budgets stay exact. Pure controls may run actual selected setup/guard and strictdecoder ASTs in explicitly owned inert namespaces, with constructor sentinel before DB; unavailable=>skip/probe0, availableNone=>assertion (genuine old-source RED), same exception identity, opaque positive=>sentinel. No fake AES/cipher or installed modules, no SDK/app/DB/network/runtime starts; controls qualify guard/data validity only. Existing real hosted original-body/affected Jobs proof remains required. Root releases author only fixture+new pure regression control+named plan+official13938 notes; shared parent/global/Git owned byRoot.
2026-12-05 Task13938 fixture-only candidate implemented within the approved four paths. Plan: Docs/Plans/IMPLEMENTATION_PLAN_jobs_encryption_fixture_keys_native_20261205.md; new focused control: tldw_Server_API/tests/CI/test_jobs_encryption_fixture_keys.py. Only the two owned setups change: three deterministic strict32-byte Base64 keys (distinct rotation replacement), canonical crypto module imports, skip only false declared-import capability, and explicit non-None probe assertions. Same skip reason and every original success assertion/action/input/budget retained; production crypto/Jobs manager byte-exact. Original source RED8FAIL12PASS0.56s; after exact-import-binding control self-review, final-control original-source RED8FAIL12PASS0.17s and final current20PASS0.16s, Python3.12.13, zero forbidden import/startup attempts. Actual strict decoder AST plus actual setup prefixes stop at owned constructor sentinel; no AES/app/SDK/DB runtime or fake installed module. Malformed31/33 controls, unavailable/probe0, availableNone/assertion, exception identity, opaque positive and scoped env covered; equal-key negative1FAIL, available-None skip negative2FAIL and wrong-import binding negative2FAIL. One preliminary import-negative preparation assertion and its unchanged-source2PASS are explicitly uncredited in plan. Whole-byte/AST inverses retain all176 original assertions, 53 other function ASTs and complete DB/action suffixes. Ruff/syntax clean; new control Black stdin clean, inherited full-fixture Black differences preserved; quality retains2 old fixture flags/control0. Raw Bandit fixture177LOW becomes179LOW, new control24LOW+1MED B102, no HIGH/errors/suppressions; existing B105 unchanged. Fixed named trusted checked-in AST exec with restricted builtins/no user or env code is a disclosed intended test-only non-vulnerability for independent security review. ADR required:no; existing058/082/059 unchanged. Independent ACTUAL/final-index and original real encryption/affected hosted Jobs qualification remain OPEN; no skipped node promoted, no encryption-runtime proof claimed. Original status/AC/DoD/history stay intact; task remains In Progress.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Test-only candidate repairs the two inherited Jobs encryption setups with three valid deterministic32-byte keys and a capability-specific unavailable skip. Available-backend None now fails; probe exceptions propagate. All176 original assertions, 53 other function ASTs, DB/action suffixes and production bytes are preserved. Final isolated source/decoder controls: original-source8FAIL12PASS -> current20PASS, with meaningful negative controls and zero forbidden starts. Scoped static/security results and raw fixed-trusted-AST B102 disposition are recorded in the unique plan. This is fixture/guard proof only: original real encryption assertions and affected hosted Jobs coverage (AC2/AC4), independent source/index review and task completion remain OPEN. Status In Progress; original AC/DoD checkboxes unchanged.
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
