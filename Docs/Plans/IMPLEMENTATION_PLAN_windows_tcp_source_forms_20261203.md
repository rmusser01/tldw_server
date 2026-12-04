# Exact Windows TCP source forms — TASK-13260.278.18.83.135

Source pin remains `5ed9317ce0a8b82dd20a65cf2ecff777718ca963`. Executed observer `fd92dfafab77b4276946c62f03106b8814a07f1e` failed source verification before collection on both Windows cells. Actual raw checkout bytes were not retained: the underlying observed serialization cause stays UNKNOWN. No original TCP case has executed in that run.

ADR required: no. Keep existing immutable source/observer and fail-closed diagnostic contracts. Admit only two independently pinned representations of the same frozen source, without normalizing runtime input or changing application, Git configuration, platform admission, timeouts, target tests or public capsule schema. ADR-059/084 govern task records.

## Stage 1: Bind frozen source and prove the guard defect
**Goal**: Independently compare existing LF pins with exact frozen Git blobs before implementation.
**Success Criteria**: Both blobs match, contain no CR and produce exact full CRLF hashes. Pure original guard accepts LF and rejects the exact canonical CRLF representation without executing either target module.
**Tests**: Read-only Git blob hash proof; appended pure source-form controls and genuine RED.
**Status**: Complete

## Stage 2: Add only exact alternate pins
**Goal**: Admit only original LF and independently computed complete CRLF bytes for each frozen target file.
**Success Criteria**: Changed bytes in either form are rejected. No strip/replace/normalization of runtime source, source rewrite, Git setting, application behavior or timeout/admission change. Git HEAD/dirty and observer guards remain intact.
**Tests**: Both exact forms, per-file changes and pure wrong-HEAD/dirty-check negatives.
**Status**: Complete

## Stage 3: Verify full pure control scope
**Goal**: Run the complete observer self-test module and static/security checks without a native/application test or listener.
**Success Criteria**: All original control assertions, observer ownership, closed metadata vocabulary, three exact nodes and300/thread source workflow profile remain intact. No raw source/paths/env added to the public capsule.
**Tests**: Whole pure module, syntax, Ruff, Black, baseline/current Bandit and source/AST integrity.
**Status**: Complete

## Stage 4: Independent review and publication
**Goal**: Freeze exact helper/tests/record/plan for coordinator review and normal publication.
**Success Criteria**: Independent actual-source review CLEAR; publication separately verified. Configure-only failures and unknown historical serialization remain explicit, with all three native TCP cases unexecuted until separately observed. Retain this plan while publication remains open.
**Tests**: Canonical record checks, final manifest and source-pin/admission preservation review.
**Status**: In Progress

Independent actual-source/security review is CLEAR at helper `6e5c7d4fa15b762a9596df5db16757084b2fc8cadb05438927e23b219fac47d2` and tests `459b22ccedc2e4a83c8b5741162b3c90cf27cfe50e802fc89f8f66b93c39b483`. All local stages and handoff are complete; normal publication remains pending, so stage4 and canonical AC4/DoD1 stay open. The two configure-only hosted failures are appended to Task111 without changing its status/criteria/history. Actual failed-run serialization is UNKNOWN and that run's three native TCP cases remain UNEXECUTED.
