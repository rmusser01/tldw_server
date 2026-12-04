# Startup guard environment aliases — Task173

Associated task: TASK-13260.278.18.83.173. ADR assessment: no new architecture decision. The existing single-source production detector, TASK-13950.6, ADR059 and ADR084 remain unchanged.

## Stage 1: Bind the native failure

**Goal:** Retain the real Windows312/313 failure and inspect the detector before changes.
**Success Criteria:** The actual guard rejects the armed fallback key; only the expected diagnostic key spelling disagrees.
**Tests:** Already consumed original5ed jobs144555994049 and144555998759; no refetch.
**Status:** Complete

Both jobs report RuntimeError for an armed TLDW_ALLOW_TEST_FALLBACK_KEYS in production, with source key tldw_production. The uppercase parameter expects TLDW_PRODUCTION. The unchanged detector checks both aliases in that order; Windows environment lookups can resolve both to the same variable. Other native outcomes remain open.

## Stage 2: Prove and repair the assertion boundary

**Goal:** Require the same real rejection while accepting equivalent marker casing.
**Success Criteria:** A real environment with both declared aliases reproduces the uppercase assertion failure. Restrict case-insensitive matching to the diagnostic marker, retain the mandatory RuntimeError and every original assertion. Wrong-marker and absent-rejection controls remain negative.
**Tests:** New alias regression first RED, then GREEN; complete standalone pure module with original tests and limits.
**Status:** Complete

No production detector, startup code, environment policy, fixture admission or timeout changes are allowed. New controls invoke the original assertion against the actual core guard; they start no services, SDKs, database, browser or model.

## Stage 3: Review, publish and qualify

**Goal:** Publish the minimal reviewed test repair and keep hosted acceptance honest.
**Success Criteria:** Syntax/style/scoped Bandit, exact inverse and independent actual/index review; normal commit/publication. Original complete Windows Services owners must pass on the repaired head before native qualification.
**Tests:** Complete pure module, closed negative controls, baseline/current static/security checks, original hosted Services owners.
**Status:** In Progress

No local Windows pass or whole native pass is implied by a portable alias control. Historical broader runner causes remain unknown.

## Verification record

The five new controls first produced one genuine alias assertion failure and four passes, with 77 original cases deselected, in 0.20 seconds. The real guard raised the same RuntimeError and lowercase source key as the hosted Windows failures. Only the marker subexpression now compares casing without changing the required error class, message boundary, production detector or armed seam.

The final complete standalone module passes 82 cases in 0.28 seconds, natural exit0, with no skip, deselection or retry and the original 300-second/thread cap. That is 77 original plus five new cases, not an additional pass count from the overlapping RED selection. Wrong APP_ENV/TLDW_NOT_PRODUCTION messages and a guard returning normally still fail the original assertion, as verified by the three negative controls.

Source SHA256 fc0ba07d93bdc05bde97caa9b7c2c13f7ad2f4539621a8132da748584b953a56. Removing only the three new test functions and reversing the marker/comment change restores the entire baseline144bd85cc83ed3ec224f7150138fb085943ebb04b44fcb25198b57f87237efa4 exactly. All ten original assert ASTs are unchanged. Both production modules retain their original hashes.

Python3.12 syntax and scoped Ruff pass. New test functions are formatted with project Black120; the pre-existing whole-module Black differences remain, so no whole-file Black-clean claim is made. Raw Bandit baseline=current12 findings: eleven LOW and one MEDIUM, zero errors and zero fingerprint additions/removals; no suppression changes. These pure tests start no application, service, SDK, browser, model or database.

Independent source/index review, normal publication and repaired-head complete Windows Services owners remain pending. Task status stays In Progress.
