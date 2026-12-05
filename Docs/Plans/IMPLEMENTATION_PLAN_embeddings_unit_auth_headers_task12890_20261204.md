# Embeddings unit fixture credentials — Task12890, 2026-12-04

Task: TASK-12890; parent qualification TASK-13260.278.18.83; Native PR4264.

The Windows3.13 full-owner invalid-provider case returned401 rather than the unchanged400/503 contract. Its exact hosted authentication branch is unknown. The module's fixture supplies hardcoded `Bearer test-api-key`, while the suite configures a different key and the shared Embeddings `auth_headers` fixture already supplies the active credential. The smallest correction is to request that fixture and forward its Authorization value. Keep the original fresh client CSRF cookie/header, user objects, cleanup, endpoint requests, response assertions and production code unchanged. No principal bypass or auth-status relaxation.

ADR assessment: no new durable decision; this test-only correction follows the existing Task12890 credential pattern. Accepted ADR019/022 security/API rules and ADR059/084 tracking rules remain unchanged.

## Stage 1: Bind evidence and reproduce the fixture defect
**Goal**: demonstrate the actual fixture body ignores changing supplied credentials.
**Success Criteria**: baseline fails the active-credential oracle using two independent inputs; no app/SDK/server/native startup.
**Tests**: exact source-body controls with fixed inert owned seam objects, plus original CSRF and cleanup checks. Such controls do not qualify actual endpoints or hosted owners.
**Status**: Complete

The actual old fixture body returned hardcoded credentials for both independently supplied values: two genuine failing credential subtests. Candidate control passes one method/two credential subtests, including owned CSRF cookie/header equality, user identities and original cleanup. The baseline wrapper's parent-method pass is not an extra passing case. No application or SDK was imported by these controls.

## Stage 2: Reuse the existing credential fixture
**Goal**: replace only the hardcoded Authorization source.
**Success Criteria**: same controls pass; complete byte/AST inverse proves unrelated fixture and test bodies/assertions unchanged; syntax, scoped static/Bandit and independent actual review resolve changed-scope findings.
**Tests**: active credentials change between fixture invocations; owned CSRF value remains identical between cookie and header; user identities and original cleanup remain exact. No production changes or assertions accepting401.
**Status**: In Progress

Local candidate source SHA256 `af793357ebf07dc58ecc3040920f6a18a285a33394d7c7140dcc628fe4bdd7b4`; new control SHA256 `ea7de53025f2221073f5999c2a885686d8be538ce870f2a8b11d2ec170fa7471`. Complete source byte/module-AST inverse is exact and159original assertions remain unchanged. Python3.12 syntax passes. Ruff uses the same configured filename for baseline/current: eight inherited findings remain exact; new control Ruff0/BlackPASS. Bandit source159LOW remains unchanged; new control has one unsuppressed MEDIUM B102 at line34, executing only trusted fixed named fixture AST in an inert owned namespace with full builtins. Independent security disposition is pending; this is not an untrusted-code sandbox. Final local controls passed with one pytest cache-path warning; unused plugin configuration warnings in earlier wrappers were not application failures. No hosted/native endpoint success is inferred.

## Stage 3: Publish and qualify the whole owner
**Goal**: normal reviewed same-PR publication and actual Windows3.13 owner execution.
**Success Criteria**: final-index review and normal cached hooks; exact-head actual test steps succeed. Old-head/local/pure controls do not close native acceptance or establish the historical401 branch.
**Tests**: new-head complete owner and required/admitted gates when the combined repaired source is ready; no unchanged retries.
**Status**: Not Started
