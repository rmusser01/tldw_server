---
id: TASK-12890
title: Stabilize Embeddings admin auth fixtures after auth module reloads
status: In Progress
assignee: []
created_date: 2026-07-04 19:03
updated_date: 2026-07-04 19:34
labels:
- tests
- embeddings
- auth
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The Discord-to-Jobs verification slice can fail Embeddings admin endpoint tests with 401 responses because the shared Embeddings admin fixtures rely on stale auth dependency keys and a hardcoded Bearer test-api-key that does not match the deterministic single-user key used by the suite.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Priority bump admin endpoint tests do not return 401 in focused runs.
- [x] #2 The Discord-to-Jobs slice progresses past the priority bump endpoint tests.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Update the shared Embeddings admin fixture to override the current auth_deps dependency keys and known endpoint-imported keys used by admin Embeddings routes.
2. Update the local auth_headers fixture to use the active deterministic SINGLE_USER_API_KEY instead of a hardcoded mismatched key.
3. Run focused priority bump tests, the Embeddings prefix, and the broader Discord-to-Jobs slice.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Updated the shared Embeddings admin fixtures to override registered route auth dependency callables and to use the active deterministic single-user key in headers.
2026-12-04 Native full-run follow-up, associated with existing auth-fixture family and parent TASK-13260.278.18.83. New exactfcab run47438334852/workflow_dispatch/attempt1/ci.yml job145413536899 Windows313 ai-embeddings-v5-core, assigned runner1000991566, actual Run release OS shard testsFAIL04:06:39-04:08:12UTC. Complete annotations1failure/1page preceded ONE consumed RAM-only log195196B/1864lines SHA924d868e12d5cb01d85987ba96cb530f5487d02aabc84496215513ca3c1d09e2, no retry/refetch. One failed node TestErrorHandling::test_invalid_provider_error returned401 versus original [400,503];104passed6skipped. Precise hosted auth branch remains unobserved. Current source shows test_embeddings_v5_unit.setup hardcodes Bearer test-api-key, whereas root tests/conftest sets SINGLE_USER_API_KEY from deterministic SINGLE_USER_TEST_API_KEY (default test-api-key-12345), and the existing shared Embeddings auth_headers fixture derives the active configured credential. Both legacy/core embedding policy reject unknown providers with400 before provider credentials. Reopen only this follow-up fixture scope; preserve prior admin-auth closeout, final summary, AC/DoD history. Proposed smallest repair: have the module setup fixture request existing auth_headers and forward only its Authorization value while retaining the original fresh per-client CSRF cookie/header and all test actions/assertions/production security. No stale-route bypass, principal override expansion, fixture cleanup rewrite, production change or401 expectation weakening. Prove actual fixture-body baseline RED and candidate GREEN under two changing provided credentials with inert owned seam objects; these are fixture controls, not app/native/endpoint runtime qualification. Current SDK guard prevents local app startup, so full owner/current-head hosted outcome stays OPEN. ADR assessment:no new durable rule, test-only active-credential reuse follows existing Task12890; accepted ADR019/022 and059/084 tracking unchanged. Unique plan Docs/Plans/IMPLEMENTATION_PLAN_embeddings_unit_auth_headers_task12890_20261204.md.
2026-12-04 Task12890 current follow-up local fixture evidence: exact original module894b4357984c0cfa0d0d8b22acdba5bf2acba0aa1312587fac6431973a11094e, candidateaf793357ebf07dc58ecc3040920f6a18a285a33394d7c7140dcc628fe4bdd7b4. Only setup(auth_headers) and Authorization=auth_headers[Authorization] changed; complete whole-file byte inverse and complete module-AST inverse exact, all159originalasserts/requests/responsecontracts/userobjects/CSRFownership/cleanup retained. New CI control executes only this trusted named fixture body in inert owned namespace, no application/installedSDK module import or runtime. Genuine baseline RED at both independent supplied Authorization values; final GREEN1method/2credentialsubtests, owned fresh CSRF cookie/header equality, identities and original cleanup verified. The earlier bare-pytest runs reported unused plugin-config warnings; final isolated-config run passed with one cache-path warning, not an application failure. Python3.12syntaxPASS. Static3.11 same-filename Ruff baseline=current8inherited/new0; new control Ruff0/BlackPASS. Bandit source159LOW unchanged/errors0; one new unsuppressed control B102line34 fixed trusted fixture-AST execution is pending independent source/security disposition (no sandbox claim/suppression/baseline growth). Evidence private task directory task12890-embeddings-auth-uturmm53; no local app/provider/server/SDK/native start, downloads, CI retry or log refetch. Actual precise hosted401 branch and new-head whole Windows owner remainOPEN; candidate is a verified fixture-precondition correction, not proof of the sole historical cause. Independent actual review requested from NativeFinal; no commit/push yet.
Independent review before next publication: Root/source preservation and independent NativeFinal ACTUAL/security reviews CLEAR at the frozen candidate. Fixed trusted named-fixture AST exec in test_embeddings_unit_auth_fixture.py:34 is a test-only non-vulnerability with full builtins/owned namespace; keep the raw MEDIUM B102 unsuppressed. Original hosted401 authentication branch remains unknown; current credential wiring is causally verified by two independent credential subtests. Full5731-file quality scan PASS/no new offenses; final index/normal cached hooks/publication and complete new-head hosted owner remain pending.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Fixed Embeddings admin auth fixture instability by overriding the actual get_request_user and get_auth_principal callables registered on Embeddings/vector-store routes, and by deriving Authorization/X-API-KEY headers from get_settings().SINGLE_USER_API_KEY. Verification: focused priority bump tests passed (2 passed); focused touched-scope command passed (44 passed); Discord-to-Jobs slice passed (3247 passed, 156 skipped); git diff --check passed; Bandit on touched tests reported no findings.
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [x] #1 Focused priority tests output captured.
- [x] #2 Broad slice output captured.
- [x] #3 Task updated with final summary.
<!-- DOD:END -->
