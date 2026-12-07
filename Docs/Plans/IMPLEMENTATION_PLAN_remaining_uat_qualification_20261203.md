# Remaining UAT qualification and publication

Parent: TASK-13260.278.18.83. Requester goal: **keep going until all UATs are validated/fixed/PR'd**.

Initial source pin: `cd42402a6ac4b5824b1b9c1fc9c426b68d0404fe`. Work stays in the existing worktree. Preserve original closeout refs, stashes and backup; do not reconcile unrelated refs or claim aggregate equality.

## Stage 1: Reconcile the existing evidence
**Goal**: Distinguish completed work from remaining acceptance.
**Success Criteria**: Account for all 59 children, preserve original records and identify existing PRs before creating another.
**Tests**: Read-only backlog-py and pinned-source review; compare closeout criteria/history with dev.
**Status**: Complete

There are 23 Done records on dev and nine additional reviewed local closeouts. Four are already represented by open PRs: #3982 (.2/UAT513), #3985 (.3/UAT514), and #3992 (.7/UAT518 and .9/UAT520). Do not duplicate those PRs or replay qualification merely because their records are not yet on dev. Five completed records await publication: .10/UAT521, .11/UAT522, .16/UAT529, .17/UAT530 and .18/UAT531.

The 27 remaining children are .19–.31, .33, .34, .36–.40, .43, .46 and .48–.52. Recorded local repairs are historical evidence; platform-specific or final native acceptance remains open unless compatible executed evidence can be independently bound and reused.

## Stage 2: Publish the completed closeouts
**Goal**: Open a reviewable PR containing the five ready records and the already reviewed English mirror correction.
**Success Criteria**: Import through backlog-py, preserve descriptions/criteria/evidence/exclusions, run normal checks and independent staged review, and publish normally. Keep original refs intact.
**Tests**: Exact source/record comparison, official locale generator and empty subsequent dry run, canonical task checks, cached hooks, no new executable-code security findings.
**Status**: In Progress

All nine relevant UAT521/522 application/test files and 39 playground locale files match their tested trees. Canonical English already contains `acp.verifyingOwner` and `acp.ownerUnavailable`. The unchanged official sync script adds exactly those two flattened public messages; the corrected bytes match the previous reviewed candidate. Twenty other public playground mirrors remain unchanged. No ACP behavior or whole-UI/type/native qualification is claimed.

UAT529/530/531 retain their original tested-source pins and actual native evidence. UAT531 explicitly preserves its failed diagnostic workflow and two `qualified=false` reports: exact case reconciliation supports the original successful workload, while the temporary raw-ID guard rejected three generated UUID case IDs. Historical causes and skipped/broader scopes remain recorded honestly.

## Stage 3: Qualify or fix the remaining UAT scopes
**Goal**: Complete each remaining acceptance with the smallest adequate evidence and causal repair.
**Success Criteria**: Bind current source and callers; reuse compatible completed evidence without refetching consumed artifacts; retain every relevant original assertion and budget; require the actual affected platform/Python/backend. Record all skips and exclusions.
**Tests**: Original affected cases and necessary neighboring modules, meaningful red/green for new repairs, scoped baseline/current lint and Bandit, independent review, then genuine native execution where required.
**Status**: In Progress

UAT532 local evidence on the initial pin: all three original audio contracts pass with exactly one controlled transcription call and zero lower-provider dispatches. The complete current processing module plus three adjacent modules has 108 cases: 101 passes, six inherited skips and one inherited XPASS; the three callers are a subset. Both uploads reach WAV input. The URL case reaches the seam with MP3 input after an existing test-mode conversion fallback, so this does not qualify URL codec/conversion completeness. Historical 141-case counts are not reused as the current inventory. Native acceptance stays open.

Prepare concrete native groups from each task's recorded scope and current owners. Windows, macOS, Python 3.13 and real PostgreSQL requirements cannot be replaced by another platform or by skips. Capacity failures require complete current owners; case-specific repairs retain complete relevant modules and shared fixture neighbors. Existing ordinary required checks remain distinct from application-test qualification.

Use normal repository fixtures, provider boundaries and offline/private caches. Do not start unapproved local services, browsers or models; install/rebuild nothing without an applicable exception. Prepare and review a concrete hosted candidate before requesting any necessary new-run exception. Same-head retries, consumed log/artifact refetches and altered budgets remain prohibited without a specific exception. No manual required-gate dispatch, policy/protection bypass, new worktree/chat/automation or spending/settings change.

## Stage 4: Publish verified results and finish the workstream
**Goal**: Ensure every UAT is represented by supported evidence and an existing or new PR.
**Success Criteria**: Close only supported scopes through backlog-py, preserve unknowns/unverified cases, review and commit related work normally, verify PR publication and remove only owned diagnostics after use. Keep this goal active until no requested UAT work remains.
**Tests**: Exact staged/committed patch, canonical records, normal hooks, independent review, published-head/PR checks, clean owned worktree and protected-ref/stash guards.
**Status**: Not Started

PR publication does not imply permission to merge a new PR or waive its human Change summary. Leave broader or unrelated acceptance open when the tested scope does not support it. Remove only this owned plan when the workstream is actually complete.

ADR check: **ADR required: no.** ADR-002/059 govern task tracking/editor use; ADR-025/030 preserve provider and egress boundaries. This work validates existing contracts and publishes reviewed evidence without establishing a new durable architecture or repository gate. Accepted ADR rationale remains unchanged.
