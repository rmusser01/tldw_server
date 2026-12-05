# Task161: controlled-journey provider stream modes

Associated task: TASK-13260.278.18.83.161.

## Scope and ADR assessment

Correct only the hosted diagnostic's provider receipt expectations and its pure controls. The immutable application remains 5ed9317ce0a8b82dd20a65cf2ecff777718ca963; original browser journeys, provider fixtures/matcher, counts, model identity, lineage, authority, budgets and cleanup remain unchanged. The consumed failing capsule does not identify which non-facts operation streamed. Source proves a price-answer validator mismatch, not a retroactive actual receipt.

ADR required: no. This fixes a diagnostic expectation to match existing calls through the provider boundary governed by [ADR-025](../ADR/025-llm-provider-adapter-routing-and-overrides.md); it establishes no new durable application, storage, security or workflow rule.

Approved operation map: facts True (QA and Chat), price rewrite False, price answer True, biology cards False, biology support judgments False. Knowledge QA defaults to streaming and both initial/follow-up queries use the same runKnowledgeQuery path; its stream executor dispatches stream=True. Query reformulation explicitly sends False. Flashcard generation omits stream (normalized to False); Claims verification explicitly forwards its False default.

## Stage 1: source contract and bounded design
**Goal**: Derive and obtain review of the exact five-operation map.
**Success Criteria**: Distinguish immutable source evidence from unobserved historical operation identity; preserve existing admission and count rules.
**Tests**: Read-only frozen journey/frontend/backend call-chain audit.
**Status**: Complete

## Stage 2: causal controls and minimal correction
**Goal**: First prove the old validator rejects the valid streaming price answer, then implement the explicit map and closed per-operation mode histogram.
**Success Criteria**: Exact map admitted; each wrong or malformed mode refused; existing model/count/lineage/cleanup controls retained.
**Tests**: New causal price receipt, all-operation wrong-mode/type and histogram privacy controls; complete standalone pure module.
**Status**: Complete

## Stage 3: static/security and independent review
**Goal**: Freeze exact helper/test bytes with scoped validation and preservation evidence.
**Success Criteria**: Baseline/current Ruff, Black and raw Bandit findings recorded honestly; unchanged original contracts verified; root independent source/index review.
**Tests**: Scoped static checks, syntax/AST inverse and source/fixture hashes. No local application/model/browser/server or native activity.
**Status**: Complete

## Stage 4: root publication and actual hosted qualification
**Goal**: Root normally publishes a meaningful new diagnostic delta and qualifies both hosted cells.
**Success Criteria**: Actual outcomes bound to the new diagnostic head; historical failures retained and no original-provider/native acceptance substitution.
**Tests**: Root-owned hosted receipts only; no unchanged retry.
**Status**: In Progress

## Evidence and limits

Root approved the exact source-backed design before implementation. Added one actual-configured-matcher price=True control against the unchanged validator: 1 failed, 106 deselected, 5 warnings in 2.40s, natural exit1, at the old non-facts streaming rejection. That first command loaded repository conftest startup config; no application process, listener, browser or model started. Subsequent full verification isolated conftest at Helper_Scripts/ci and retained the original guarded child settings imports and immutable manifest Git reads with root confirmation.

Corrected only the five-operation mode map, its exact boolean checks and closed chatStreams histogram; retained factsStreams. Pure test inputs now use the source-backed price=True payload. Added 38 cases: actual-matcher price positive, support-judgment positive, 35 wrong-mode/malformed-type cases covering all five operations, and histogram refusal/privacy. The complete standalone module passed 144 cases, 3 warnings in 41.79s, natural exit0, with no skips. Existing warnings are the unknown pyproject plugins option and two mock-server FastAPI lifespan deprecations.

APPENV Python3.12.13 plus the existing dependency overlay, named pytest_timeout/pytest_asyncio plugins, no plugin autoload/cacheprovider, no Docker/model downloads and private TMP/cache paths were used. No real services, browser, model or SDK runtime started. No package installation or network/log/artifact access occurred.

Configured Python3.11 static checks: both files parse, Ruff exit0 and Black check exit0. Raw Bandit exit1 before and after: baseline 62 LOW (55 B101, 2 B404, 5 B603), current 71 LOW (64 B101, 2 B404, 5 B603), no MEDIUM/HIGH/tool errors. Nine new LOW B101 findings are the added test assertions, retained unsuppressed for independent review; no suppression or baseline change. Existing import/process findings are unchanged.

The entire original test AST is restored by removing the four new test functions and reversing only the two synthetic price-mode inputs. All 55 original assertions remain exact; current total64. Helper AST outside the two reviewed functions and operation constants is exact, and the original required-count map is exact. Both original journeys, the workflow and configuration hashes are unchanged. All 12 provider response files plus the configuration matcher and server are byte-exact to immutable5ed (14 files).

Independent source/security/index review and actual hosted qualification remain open. The consumed failing operation identity remains unobserved; no retroactive receipt or original-provider/native acceptance is claimed. Root alone handles publication of this meaningful new diagnostic delta. No Git/index/ref mutations, API/log/artifact reads or runtime activity by the implementer.

Independent root-dispatched actual-source/security review is now CLEAR for helper916633cd1c0c6c98dce5fa1a8a6db65d22503c8f8ab56b7bd2727607f943cc99 and testsd7b80ee99212e644814defad10e4672a64fc4b1d32c49a2f2f11642d815cb84b against published TEMP953660261d0694298811387723dcbd499f3801cb. The reviewer independently traced immutable5ed Knowledge QA streaming, explicit Chat mode, rewrite False, flashcard gateway default and Claims forwarding. Strict boolean validation, count/model/error/embedding verdicts and histogram privacy are preserved. Final INDEX review, normal hooks/publication and genuine hosted results for both cells remain pending. No original missing-provider input or historical receipt identity is inferred.

## Verified publication and new hosted run

Verified normal meaningful diagnostic publication: TEMP77c0df820ffc0f6d6cda6af07222a6563c0f1ac8, parent953660261d0694298811387723dcbd499f3801cb, tree34b8b9af8d2ffafdf11010d52f77cf21f4be154e; exact4files25167-byte staged/committed patchSHA0a3c685b62b33bee8c24a7fc37b1d38c1a5e5c4f60c305e185c48eee29518f57. Actual/source/security and FINALSTAGED independent reviews CLEAR; normal cached hooks, commit and exact953 lease push pass with no bypass. Push automatically created ONE new run47374516669 exact77/push/attempt1/uat390-391-controlled-qualification.yml, first complete2-endpoint census0retries found two QUEUED/unassigned jobs145185953577 pg-single and145185953948 sqlite-single. No manual retry/dispatch, no actual pass inferred. Application remains frozen5ed; original missing-provider inputs and prior failing receipt identity remain unverified. Protected window returned Native8d, preserved all16tracking-file raw bytes against saved stash and29owned untracked WIP payloads. A mode-only guard issue exposed git restoring9official-task files0644 versus backlog-py NamedTemporaryFile0600; root proved all raw bytes exact, restored only task modes and dropped only its own temporary stashca889420be5f343c91492439ca3a873435d6078a after recovery, retaining prior stash top9a0f3f8aaeb7fc9c139f984f12d98c401c1475f5 and protected objects individually. No aggregate-ref equality asserted. Both genuine hosted cells and all original/native acceptance remain OPEN.
