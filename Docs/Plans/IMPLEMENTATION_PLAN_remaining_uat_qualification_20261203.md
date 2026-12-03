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
**Status**: Complete

Published normally in [PR #4199](https://github.com/rmusser01/tldw_server/pull/4199) at `5ed9317ce0a8b82dd20a65cf2ecff777718ca963`. Fresh complete check/review metadata: OPEN, unarmed, four successful checks, seventeen configured skips, one neutral check, no failed checks or unresolved review threads. These are metadata observations, not application qualification or a merge authorization. The authored body remains unchanged.

All nine relevant UAT521/522 application/test files and 39 playground locale files match their tested trees. Canonical English already contains `acp.verifyingOwner` and `acp.ownerUnavailable`. The unchanged official sync script adds exactly those two flattened public messages; the corrected bytes match the previous reviewed candidate. Twenty other public playground mirrors remain unchanged. No ACP behavior or whole-UI/type/native qualification is claimed.

UAT529/530/531 retain their original tested-source pins and actual native evidence. UAT531 explicitly preserves its failed diagnostic workflow and two `qualified=false` reports: exact case reconciliation supports the original successful workload, while the temporary raw-ID guard rejected three generated UUID case IDs. Historical causes and skipped/broader scopes remain recorded honestly.

## Stage 3: Qualify or fix the remaining UAT scopes
**Goal**: Complete each remaining acceptance with the smallest adequate evidence and causal repair.
**Success Criteria**: Bind current source and callers; reuse compatible completed evidence without refetching consumed artifacts; retain every relevant original assertion and budget; require the actual affected platform/Python/backend. Record all skips and exclusions.
**Tests**: Original affected cases and necessary neighboring modules, meaningful red/green for new repairs, scoped baseline/current lint and Bandit, independent review, then genuine native execution where required.
**Status**: In Progress

UAT532 local evidence on the initial pin: all three original audio contracts pass with exactly one controlled transcription call and zero lower-provider dispatches. The complete current processing module plus three adjacent modules has 108 cases: 101 passes, six inherited skips and one inherited XPASS; the three callers are a subset. Both uploads reach WAV input. The URL case reaches the seam with MP3 input after an existing test-mode conversion fallback, so this does not qualify URL codec/conversion completeness. Historical 141-case counts are not reused as the current inventory. Native acceptance stays open.

Prepare concrete native groups from each task's recorded scope and current owners. Windows, macOS, Python 3.13 and real PostgreSQL requirements cannot be replaced by another platform or by skips. Capacity failures require complete current owners; case-specific repairs retain complete relevant modules and shared fixture neighbors. Existing ordinary required checks remain distinct from application-test qualification.

### Full qualification at the frozen published head

The unexecuted seventeen-group proposal at local commit `cbb58596b5c3061b225a8ce42fd205d9e033941e` was useful diagnostic preparation, but the completion audit found that it cannot establish literal whole-shard and whole-matrix AC3s. It is superseded. Its six self-tests, privacy/xfail/teardown red-green controls, real observer probes, scoped checks and independent review are historical diagnostic verification, not application qualification. The four unpushed temporary workflow/observer/test/manifest files are removed; their source remains in that commit's history. No application or existing test/workflow has been modified by this change.

Use the existing, documented **non-publishing full qualification** route from `Docs/Development/CI_REQUIRED_GATES.md`, together with the two existing domain workflows. Freeze the already published [PR #4199](https://github.com/rmusser01/tldw_server/pull/4199) branch at `5ed9317ce0a8b82dd20a65cf2ecff777718ca963`; independently verify remote/REST heads before execution. There is no need to publish a temporary runtime workflow, push more work to that branch, or dispatch protected gates by hand.

Concrete proposed commands, **not executed; requester approval required**:

```bash
gh workflow run ci.yml --repo rmusser01/tldw_server \
  --ref codex/uat-validated-closeouts-20261203 -F nightly=false
gh workflow run frontend-ux-gates.yml --repo rmusser01/tldw_server \
  --ref codex/uat-validated-closeouts-20261203
gh workflow run jobs-suite.yml --repo rmusser01/tldw_server \
  --ref codex/uat-validated-closeouts-20261203
```

The current CI definition has **1,210 native matrix jobs**, plus its ordinary lint, syntax, summaries, real rate-limit and checked-package jobs:

| Native axis | Whole shard jobs | Existing per-job maximum |
|---|---:|---:|
| Linux / Python 3.12 | 220 | 60 minutes |
| Linux / Python 3.13 | 218 | 60 minutes |
| macOS / Python 3.12 | 193 | 60 minutes |
| Windows / Python 3.12 | 193 | 60 minutes |
| macOS / Python 3.13 | 193 | 35 minutes |
| Windows / Python 3.13 | 193 | 35 minutes |

Retain the actual workflow's commands, 55-minute Linux watchdog, configured 300-second default, embedded test deadlines, admission rules, complete owner paths, setup actions and original platform-specific timeout-plugin behavior. Real model opt-ins remain unset; the root suite defaults AUTO_DOWNLOAD_MODELS=false. No provider keys or model-download opt-ins are introduced. Normal hosted dependency setup, managed PostgreSQL services, actual Chromium, fixture-owned loopback servers and worker processes are part of this materially larger proposal. Skipped/unadmitted model, Redis, pgvector or unsupported-platform cases do not become qualified.

Whole-scope obligations include the six-directory integrations owner on applicable native axes; Ubuntu 3.13 Chat integration and both unit owners; Windows Chat_NEW integration/property, Chat integration, media-audio, evaluations integration/property and Services owners; all four current Ubuntu 3.12 AuthNZ partitions that replaced the old b-z owner; and the complete native matrix itself for .48. The existing Jobs Suite supplies its SQLite predecessor and entire real-PostgreSQL pg_jobs owner; two targeted PG modules cannot replace it. Its original coverage commands/fixtures/budgets remain unchanged. The unchanged full UX workflow supplies both onboarding (35 minutes) and UX smoke (55 minutes), including actual builds, health checks, all original stages, actual Chromium and the all-pages gate with zero all-pages retries.

The completion audit covers every remaining child's AC/DoD, not only the easier targeted cases. All twenty-seven AC3s are still unchecked. Bind each mandatory case and natural process/job-step outcome at the observed exact head, preserve original causes as unknown where not established, explicitly disposition all skips/xfails/XPASS and unavailable paths, and run/review causal fixes without weakening assertions or admission. Capture each new log/artifact once into RAM with bounded redacted queries; consumed historical evidence is never refetched without its specific exception.

Shared-prerequisite reconciliation: the specific old Chatbook case_sensitive review gap is already closed by accepted Done UAT523 / Task .12, recording [tldw_chatbook PR #2950](https://github.com/rmusser01/tldw_chatbook/pull/2950), main merge `64ab237bde673919d47e4f33f3b10cf14ccbf05d` and true/false/default/omitted-update regressions. That is a companion-repository commit, not a server-ancestry assertion. Do not reopen or rerun accepted companion work solely from stale notes. Accepted Done UAT556 / Task .45 similarly closes its particular historical Prompt shutdown investigation; its unknown historical cause remains recorded and does not certify a different current source automatically.

Authoritative checks so far: all four existing UAT PRs remain OPEN/unarmed at their expected heads. PR #4199's CodeRabbit comment explicitly skipped automated review; Qodo is paused for credits. These are not review approvals; completed independent review remains the review evidence. No billing/settings action is needed. A complete pinned-dev run/check inventory (two successful endpoints) found license dispatch, docs, queue and post-merge pre-commit only, with no current executed whole CI/native matrix to reuse. Live effective dev rules read-only confirm the seven legacy strict contexts bound to app15368 plus the trusted license context. ADR115 is Proposed and its cutover cannot be assumed from source prose.

Strict acceptance must come from the genuine PR-event required orchestration and trusted license status on the closeout PR, under existing ADR096/106 admission. A diagnostic dispatch does not substitute for protected PR contexts; a configured skip is not an application pass. Inspect selected-lane verdicts and actual executed scope, plus current-base/ready state when a separately authorized merge is actually due. This goal authorizes validation/fixes/PRs, not merging a new PR or waiving its human summary.

The earlier seventeen-group approval question is superseded by this larger canonical proposal. No workflow has been dispatched, no temporary runtime workflow has been published, and no new hosted/local service, browser, model or dependency installation has started. Request one explicit scoped execution exception only after this concrete proposal's independent review; elapsed time and automatic goal continuation are not approval.

Use normal repository fixtures, provider boundaries and offline/private caches. Do not start unapproved local services, browsers or models; install/rebuild nothing without an applicable exception. Prepare and review a concrete hosted candidate before requesting any necessary new-run exception. Same-head retries, consumed log/artifact refetches and altered budgets remain prohibited without a specific exception. No manual required-gate dispatch, policy/protection bypass, new worktree/chat/automation or spending/settings change.

## Stage 4: Publish verified results and finish the workstream
**Goal**: Ensure every UAT is represented by supported evidence and an existing or new PR.
**Success Criteria**: Close only supported scopes through backlog-py, preserve unknowns/unverified cases, review and commit related work normally, verify PR publication and remove only owned diagnostics after use. Keep this goal active until no requested UAT work remains.
**Tests**: Exact staged/committed patch, canonical records, normal hooks, independent review, published-head/PR checks, clean owned worktree and protected-ref/stash guards.
**Status**: Not Started

PR publication does not imply permission to merge a new PR or waive its human Change summary. Leave broader or unrelated acceptance open when the tested scope does not support it. Remove only this owned plan when the workstream is actually complete.

ADR check: **ADR required: no.** ADR-002/059 govern task tracking/editor use; ADR-025/030 preserve provider and egress boundaries. This work validates existing contracts and publishes reviewed evidence without establishing a new durable architecture or repository gate. Accepted ADR rationale remains unchanged.
