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

### Reviewed temporary native candidate

The explicit module inventory is `Helper_Scripts/ci/uat_remaining_scopes.json`; the temporary observer and workflow change no application code, tests, fixtures, assertions or policies. Every matrix scope runs in its own pytest process. All source paths exist, and parameter identities use position indices rather than generated UUID values. Reports contain source hashes and lifecycle outcomes, never test payloads, parameter values, credentials or fixture return values. Natural process and job-step success must be verified separately; a report cannot pronounce the whole product qualified.

| Platform | Groups | Tasks |
|---|---|---|
| macOS / Python 3.12 | audio batch; MCP reaping; scraping | .19, .28 and applicable .22/.24/.29/.30/.34/.46/.52 controls |
| Windows / Python 3.12 | scraping; sandbox; Claims; filesystem/contracts; Chat; Audio; Evaluations | .20–.24, .26/.27/.29/.30/.33/.34/.37–.40/.46/.52 |
| Linux / Python 3.13 | streaming; route/CI contracts plus supported POSIX Notes | .25/.26/.31/.48 |
| Linux / Python 3.12 | route/CI contracts; Chat fixture ownership | .31/.48/.49 |
| Linux / Python 3.12 + PostgreSQL 18 | grants/bootstrap; Jobs transactions; schema locks plus Claims persistence | .21/.36/.43/.50 |

This is seventeen explicit native groups covering twenty-six tasks, not a claim that historical whole-owner case counts are unchanged. Preserve the configured 300-second case limit, every embedded deadline, Linux's 55-minute outer cap and the 60-minute native job cap. Windows explicitly enables the configured timeout plugin with its thread watchdog; current canonical Windows integration argv omits that plugin, so this diagnostic is a stronger watchdog, not identical argv. The outer Linux watchdog uses TERM rather than diagnostic ABRT; timeout never qualifies as success. PostgreSQL comes only from three isolated managed hosted services; normal official fixtures own database creation and teardown. No Redis/pgvector qualification is claimed. Private offline HF/Torch/NeMo paths prevent shared-model-cache access or model downloads.

Task .51 / UAT562 separately needs the actual unchanged `frontend-ux-gates.yml` on the frozen published diagnostic ref: both 35-minute onboarding and 55-minute UX-smoke jobs, including production builds, backend health, all original stages and the full all-pages gate. This workflow's existing `workflow_dispatch` is not one of dev's seven required statuses; a separately approved qualification must not substitute for PR gate statuses. It starts Chromium, frontend/backend and loopback mock OpenAI only on hosted runners. Current allowlist emptiness does not prove route execution. All-pages retries stay zero; other configured workflow behavior remains unchanged.

Independent scope review supports the complete four-module macOS audio scope for .19 and the complete macOS MCP module for .28; these are case-specific defects, not whole-owner capacity claims. Claims uses five complete Windows modules plus its complete PostgreSQL persistence module on Linux, explicitly split-platform coverage. .49's three ordered complete modules share one process to retain cached-limiter ownership; they are not relabeled as the historical seventeen-module run. POSIX-only cases skipped on Windows require positive Linux/macOS counterparts. Historical causes, inherited skips/XPASS, broader native axes, whole integrations, strict required gates and separate Chatbook acceptance remain honestly open until independently supported.

Local observer verification: six meaningful self-tests pass, including causal red/green for exception-form xfail reports, `::` inside private parameter IDs and skips/xfails hiding failed, missing or duplicate teardown. Initial real-probe harness configuration was invalid, then the real probe caught the xfail representation bug; neither was an application failure. The corrected real tiny pytest probe has two positive cases, one ordinary skip and one expected failure, correctly distinguished with complete positive lifecycle phases and no exported parameter values. A probe-only cache-path warning is retained. Two complete main-entry probes then have three positive cases, one skip and one expected failure; a deliberate source mutation makes the wrapper reject pytest's zero exit. These final probes have no warning and import no application. Python3.12 syntax and all seventeen scope paths pass; Ruff clean, Bandit zero findings/errors, workflow actionlint clean after correcting unsupported job-level contexts and YAML merge keys. The global `*.json` ignore requires explicitly staging only the owned scope manifest. Independent review also added the three complete macOS regex/external-tool/executor neighbors and complete tracked Helper_Scripts source coverage; the same pinned-tree guard runs after the test process even on failure. No hosted job, service, browser or dependency installation has been started. Publication/execution awaits one concrete scoped requester approval after final candidate review.

Use normal repository fixtures, provider boundaries and offline/private caches. Do not start unapproved local services, browsers or models; install/rebuild nothing without an applicable exception. Prepare and review a concrete hosted candidate before requesting any necessary new-run exception. Same-head retries, consumed log/artifact refetches and altered budgets remain prohibited without a specific exception. No manual required-gate dispatch, policy/protection bypass, new worktree/chat/automation or spending/settings change.

## Stage 4: Publish verified results and finish the workstream
**Goal**: Ensure every UAT is represented by supported evidence and an existing or new PR.
**Success Criteria**: Close only supported scopes through backlog-py, preserve unknowns/unverified cases, review and commit related work normally, verify PR publication and remove only owned diagnostics after use. Keep this goal active until no requested UAT work remains.
**Tests**: Exact staged/committed patch, canonical records, normal hooks, independent review, published-head/PR checks, clean owned worktree and protected-ref/stash guards.
**Status**: Not Started

PR publication does not imply permission to merge a new PR or waive its human Change summary. Leave broader or unrelated acceptance open when the tested scope does not support it. Remove only this owned plan when the workstream is actually complete.

ADR check: **ADR required: no.** ADR-002/059 govern task tracking/editor use; ADR-025/030 preserve provider and egress boundaries. This work validates existing contracts and publishes reviewed evidence without establishing a new durable architecture or repository gate. Accepted ADR rationale remains unchanged.
