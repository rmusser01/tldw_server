# Remaining UAT qualification and publication

Root workstream: TASK-13260. Current CI-repair cohort: TASK-13260.278.18.83. Requester goal: **keep going until all UATs are validated/fixed/PR'd**. The 59-child CI cohort is not the whole root workstream.

Initial source pin: `cd42402a6ac4b5824b1b9c1fc9c426b68d0404fe`. Work stays in the existing worktree. Preserve original closeout refs, stashes and backup; do not reconcile unrelated refs or claim aggregate equality.

## Stage 1: Reconcile the existing evidence
**Goal**: Distinguish completed work from remaining acceptance.
**Success Criteria**: Account for all 59 children, preserve original records and identify existing PRs before creating another.
**Tests**: Read-only backlog-py and pinned-source review; compare closeout criteria/history with dev.
**Status**: Complete

There are 23 Done records on dev and nine additional reviewed local closeouts. Four are already represented by open PRs: #3982 (.2/UAT513), #3985 (.3/UAT514), and #3992 (.7/UAT518 and .9/UAT520). Do not duplicate those PRs or replay qualification merely because their records are not yet on dev. Five completed records await publication: .10/UAT521, .11/UAT522, .16/UAT529, .17/UAT530 and .18/UAT531.

The 27 remaining children are .19–.31, .33, .34, .36–.40, .43, .46 and .48–.52. Recorded local repairs are historical evidence; platform-specific or final native acceptance remains open unless compatible executed evidence can be independently bound and reused.

### Complete root-workstream inventory

A later complete official source census traversed actual parent links across active, completed and archived task records: **616 descendants plus root = 617 records**. At that census, 517 were Done, 99 In Progress and one To Do. The raw 100 not-Done records comprised 88 distinct finding/repair records, ten parent/orchestration records and two archived duplicates. Fifteen had all AC checked; none had both all AC and all DoD checked. These are working-tree record counts, not proof that every finding is still unqualified: the four validated Done records already published in PRs #3982/#3985/#3992 must be overlaid rather than duplicated or reopened.

The two archived records are explicitly disposed duplicates: TASK-13260.75.2 belongs to accepted Done .75.1, and .282 belongs to accepted Done .59. Preserve that history; their unchecked boxes are not new implementation obligations or passing test evidence.

Outside Task83, the finding/repair records at that census were:

- TASK-13260.203 and .280.
- TASK-13260.277 children .1/.2/.4/.6/.9/.10/.11/.15/.25.
- TASK-13260.278 children .3/.4/.5/.5.1/.11/.13/.19.
- TASK-13260.278.17 children .1/.2/.10/.52/.53/.54/.55/.58/.59.
- TASK-13260.278.18 children .4/.5/.36/.50/.51/.52/.53/.54/.55/.56/.58/.59/.60/.61/.62/.63/.64/.65/.66/.67/.68/.69/.70/.71/.72/.80.
- TASK-13260.281 children .1/.2/.3/.4.

Root, .75, .278, .278.9, .278.17, .278.18, .278.18.81, .278.18.82, .278.18.83 and .281 are the ten parent/orchestration records. Do not infer parent completion from a narrower passing child or checked boxes alone. The full hosted matrix can supply many hosted/native obligations, but not the fresh four-cell UAT, native extension/account recovery, actual model-output criteria or every controlled-provider integrated journey.

In particular, **UAT261 / TASK-13260.203 remains open**. Its unchanged native TestBot criterion requires exactly `BEEP BOOP.`; the latest recorded post-merge native answer lacks the period. The requester allowed continuing the matrix while keeping this finding open, not dropping it from eventual all-UAT completion. Prior diagnosis established variation after the captured provider boundary without a causal application defect. No hardcoded response, model tuning, blind retry, old-evidence refetch or current runtime success is justified. Hosted smoke mocks do not establish this real-provider acceptance.

The .278.3/.4 controlled-provider integration follow-ups and .278.18.64–.72 hosted/native follow-ups remain explicit despite their checked ACs. Preserve the original criteria and notes. Do not use the current root inventory to overwrite existing Done records in published PRs.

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

The requester explicitly approved the full scope, needed hosted services/browsers/dependency installs and necessary causal fixes on 2026-12-03. The following normal commands were each executed **once**, after exact REST/remote head and deduplication guards:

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

The earlier seventeen-group proposal is superseded. Explicit execution approval is now received and the former approval blocker is cleared. Exact approved published head: `5ed9317ce0a8b82dd20a65cf2ecff777718ca963`. Started runs: [CI 47175053907](https://github.com/rmusser01/tldw_server/actions/runs/47175053907), [UX 47175073444](https://github.com/rmusser01/tldw_server/actions/runs/47175073444), [Jobs 47175086748](https://github.com/rmusser01/tldw_server/actions/runs/47175086748). Each is independently bound to workflow_dispatch/attempt1/correct path and branch. Initial complete jobs collections: CI11 (9queued/2skipped), UX4 (2queued/2skipped), Jobs3 (1queued/2skipped), one page each; no executable pass or failure was inferred. Keep these real run handles, never redispatch merely because observation is delayed. No temporary runtime workflow has been published, and no local service/browser/model/install or protection/settings/billing change was made. This approval covers the specified hosted work; existing local infrastructure restrictions and no-blind-retry/consumed-evidence rules remain in force.

Use normal repository fixtures, provider boundaries and offline/private caches. Do not start unapproved local services, browsers or models; install/rebuild nothing without an applicable exception. Prepare and review a concrete hosted candidate before requesting any necessary new-run exception. Same-head retries, consumed log/artifact refetches and altered budgets remain prohibited without a specific exception. No manual required-gate dispatch, policy/protection bypass, new worktree/chat/automation or spending/settings change.

### Controlled-provider UAT390/391 follow-up

The source-only completion audit confirms that the successful UX workflow does not select either strict journey and the existing tiers launcher cannot provide both required engines unchanged. Under the requester's hosted approval, prepare one separate non-required diagnostic selecting the unchanged `ingest-search-chat.spec.ts` and `notes-flashcards.spec.ts` on SQLite single-user and official restricted PostgreSQL single-user. Its application/build/spec source stays frozen at `5ed9317ce0`; the three existing qualification runs and required workflows remain untouched. This is two positive cases per cell, not a four-auth-cell, fresh-install, real-model or full-release claim.

1. **Freeze contracts (Complete):** existing TASK-13260.278.3/.4 own the work. Keep all exact-source, literal citation, absent-price, five-card/save/review/schedule/analytics assertions, 360/300-second budgets, workers1/retries0 and `TLDW_LIVE_TIER_UAT=1`. Use unchanged `ci-journeys.json` inference only; no browser-fulfilled application APIs or seeded results. Record SQLite-only Prompts separately.
2. **Prepare minimal diagnostic (Complete):** one exact-branch push-triggered contents-read workflow, an explicitly invoked pytest driver and pure negative controls. Reuse official `pg_restricted_backend` through browser/backend shutdown, normal AuthNZ initialization, isolated paths, production frontend, actual Chromium and public DB factories. Scrub administrative DSNs from app children; verify actual storage bindings and exact created/read-back identities. Transparent provider observation delegates the unchanged fixture selection and records only operation counters/fixture IDs. Require exact case inventory, no skips/retries/global errors and successful owned cleanup.
3. **Review and execute once (In Progress):** meaningful failing pure controls then minimal implementation, syntax/Ruff/Bandit and actionlint, normal cached hooks and independent actual/staged review. Publish the diagnostic normally, bind the workflow/source SHA and execute each cell once. No protected-context dispatch, retry, existing gate/admission change or local browser/server/model/install.
4. **Reconcile and publish (Not Started):** require four positive journey results plus engines, provider operations, canonical readback and cleanup. Retain all failure/skip/unknown evidence and close only the supported controlled-provider follow-ups through backlog-py; remove only owned temporary runtime files after their useful execution and publish honest records.

ADR required: no new durable decision. ADR-020/080 govern storage and checkout ownership; ADR-025/030 preserve provider/egress boundaries; ADR-059 governs records. The diagnostic validates existing contracts without changing application behavior, public API, persistence policy or required CI admission.

Preparation found that the new workflow is unregistered: one registry GET returned404, with no retry or dispatch. [GitHub's manual-run contract](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/manually-run-a-workflow) requires the workflow on the default branch. The original manual-only design is therefore superseded by one legitimate push-triggered diagnostic on `codex/uat390-391-controlled-qualification-20261203`, path-filtered to its three runtime/test files, with explicit push/ref/first-attempt job guards. This uses the already approved hosted scope; it creates no protected PR context and changes no existing gate or repository setting. Only the reviewed diagnostic branch's first publication is intended to start the two jobs. Current source analysis also records Prompts and Chat Workflows as SQLite-only/unexercised exceptions; actual owned PG proof is AuthNZ, Media, ChaCha (Notes/Chat/Flashcards) and Jobs, not a claim about every server database or domain.

Final source preparation has69 passing pure controls, with no local application/PG/browser/model start. Review caught and reproduced an actual sparse-path outer-pytest importlib split-state defect; outer-only `--import-mode=prepend` fixes it, with shared-state and fatal-teardown regressions. No app/build/spec/Playwright semantics changed. Ruff/Black/Python3.12 syntax/actionlint pass. Actual Bandit exit1 contains36 LOW findings (30 test assertions, two subprocess imports, four fixed-argument/no-shell calls), zero medium/high or errors, no suppressions; independent security review found no actionable vulnerability in those calls. Final reviewed workflow/driver/test SHA256s are respectively `d6eccac7d160a2f3923b475f5777f4cf2fd05d040374765771b3a119476319c9`, `23e0b95e0193263b9847f5c55f2a2a026ca58ba1d6a9619b38033753b7964703`, `4d66511af9b7ddd907c6b166f464c5029c1d06c00f1a7e28199777eb0e87627d`. The legitimate browser job is enrolled in the existing strict inventory; that entire contract file passes88 cases. Final staged review/hooks/commit and actual hosted execution remain pending; neither cell is qualified from these local controls.

### First actual full-CI failure: six omitted regression modules

TASK-13260.278.18.83.63 owns the newly observed Shard coverage guard failure: exact frozen `5ed9317ce0` / run `47175053907` / workflow_dispatch / attempt1 / `.github/workflows/ci.yml` / job `144498525904` / assigned runner `1000982853`. The actual assignment-check step failed. The complete single annotation was bound before ONE RAM-only log read: 25,271 bytes, 311 lines, SHA256 `15fb79000b9899e82a678461450fa0d519984d90bb20a8e20975dcd51dabaa3a`. It identifies six real missing modules, not a product test failure. The consumed log and annotation readers are closed normally; never refetch them.

1. **Causal binding (Complete):** unchanged local guard reproduced exactly six uncovered files, with ignore4/baseline35 intact. Thirty-six new controls then failed for missing ownership across all six native axes.
2. **Minimal assignment repair (Complete):** add `Character_Chat/test_alias_and_history_window.py` to legacy core, `test_world_book_service_reuse.py` to legacy worldbook, `Embeddings/test_dedup_banding.py` to embeddings core, `Workflows/test_pause_wait_backoff.py` to Workflows engine, and both `perf/test_benchmarks_smoke.py` / `test_query_counting.py` to core utilities. Thirty explicit path insertions cover five source matrices plus inherited Windows3.13. Removing only those inserted paths reproduces the old YAML byte-exactly. No old path, test/assertion, budget, guard, baseline/ignore or admission is removed or changed; the native job count stays1,210.
3. **Local verification/review (In Progress):** complete workflow-contract file70passed/5warnings/5.90s; current guard zero new uncovered (923 patterns/5714 test files, ignore4/baseline35 unchanged). All six affected modules53passed/2warnings/55.52s under supported local macOS/Python3.12.13 with the already approved dependency overlay, normal fixtures/private Jobs path, Docker autostart disabled and model downloads disabled; no local infrastructure started. These local cases do not substitute for hosted native axes. Source-only independent review CLEAR; actionlint clean. Scoped baseline/current Bandit0findings0errors; the one new Ruff import-order diagnostic was corrected by the normal formatter, then Ruff clean. Existing scanner comment warnings are retained. Final staged review/hooks/publication remain required.
4. **Publication and hosted follow-up (Not Started):** publish a separate reviewed fix. Leave the useful frozen-head run and its branch alone; no retry/cancel. A necessary fresh-head qualification after causal repairs remains separate from this local fix and the continuing original native executions.

The one complete20:26:57UTC census retained CI1,225jobs/13pages:11success, one known guard failure, five configured skipped,1,204queued and four assigned running. Jobs PostgreSQL remains assigned/running; SQLite's completed binding is reused. Sixteen successful metadata endpoints/zero retries, completed UX reused without GET. Three completed native jobs were strictly bound from that SAME full jobs collection (positive runner/completed-success job/actual release-OS test step/all admitted steps completed success or skip): macOS3.13 admin-a-api `144555904434`, Windows3.13 core-security-http-hop `144555904478`, and Windows3.13 core-audit-unified `144555904479`. These are executed jobs, not case counts or whole-matrix qualification. No logs/artifacts were read for their success.

## Stage 4: Publish verified results and finish the workstream
**Goal**: Ensure every UAT is represented by supported evidence and an existing or new PR.
**Success Criteria**: Close only supported scopes through backlog-py, preserve unknowns/unverified cases, review and commit related work normally, verify PR publication and remove only owned diagnostics after use. Keep this goal active until no requested UAT work remains.
**Tests**: Exact staged/committed patch, canonical records, normal hooks, independent review, published-head/PR checks, clean owned worktree and protected-ref/stash guards.
**Status**: In Progress

PR publication does not imply permission to merge a new PR or waive its human Change summary. Leave broader or unrelated acceptance open when the tested scope does not support it. Remove only this owned plan when the workstream is actually complete.

Three bounded source-repair records, TASK-13260.281.1/.2/.3, have independent approval for record-only closure. Their two ACs explicitly separate live UAT. PR #3096 is actually merged (2026-10-03), reviewed head `c0199fdeaf32aab307729dedd26150202b11c451`, merge `4c4f197f68481664c58d4553bbfbb45dae157e28`; the merge is an ancestor of published `5ed9317ce0`. All final Qodo/LF/caller-provenance follow-ups are present in that merged source and its records. The official CLI closeouts preserve historical tests, nonzero global typechecks and live-UAT exclusions. Normal cached hooks, independent exact staged review, commit and remote/REST/GraphQL publication verification passed; published in [PR #4242](https://github.com/rmusser01/tldw_server/pull/4242), head `7eac4c1e79e21a0fc2f835f75bed507cc1abe933`, stacked on the frozen #4199 branch. This closes neither .281.4 nor parent .281 nor any original live-runtime finding.

### Observed full qualification progress — 2026-12-03

The complete Frontend UX Gates run `47175073444`, exact `5ed9317ce0` / workflow_dispatch / attempt1, completed SUCCESS. Both executed jobs are independently bound to assigned runners and every admitted step: UX Smoke `144498585943` (27 success, one configured failure-log skip) and Onboarding `144498586426` (21 success, one configured failure-log skip). Actual builds, backend/health, Chromium, all original UX stages, all-pages, onboarding and quickstart standalone smoke succeeded. Full-jobs evidence SHA256 `0297e0897416585285a3fcef82ffce53edf4a643ea89bb217d3fd43fffcde8ea`; no logs/artifacts or individual case counts consumed. Cache and reuse this completed exact binding; it does not select UAT390/391 journeys or qualify native/strict/root live acceptance.

The one complete 19:55 UTC pending-only census retained CI11 jobs (five success, two assigned running, two queued, two configured skipped) and Jobs4 (SQLite success, PostgreSQL queued, two configured skipped), zero observed failures and four successful metadata endpoints with zero retries. Native matrix jobs were not yet created. Counts are sequential, not atomic. SQLite job `144498630799` / runner `1000982662` independently binds the actual unchanged `Run Jobs tests (SQLite only)` step and all thirteen admitted steps to completed SUCCESS; no PostgreSQL or full-Jobs verdict follows. No retry/cancel/extra pending metadata GET occurred. Completed UX was reused without GET. Every remaining Task83 AC3 stays unchecked.

The later official four-ref audit confirms .83.2/.3/.7/.9 are Done with AC3/3 and DoD6/6 in already published PRs #3982/#3985/#3992; all original criterion text and descriptions match. Overlay those qualified records rather than reopening or duplicating them. Accounting for those four and the three bounded .281 closeouts leaves 91 distinct active pending records in this source reconciliation (81 findings/repairs plus ten orchestration records); the two explicit archived duplicates remain separately disposed. This count describes reconciled records, not unexecuted cases.

Further independent record-only review supports the bounded UAT359, UAT360 and .281.4 closeouts. UAT359's criterion expressly permits an unresolved diagnosis; the causal startup-default/typed-detail repair and later accepted complete-source answer/canonical reload satisfy its successful-response branch, while candidate9's abort producer and original provider delay remain unknown. UAT360's actual criteria require parity plus truthful assessment, not a corrected model answer: the ORIGINAL128px/3982-character payload parity is recorded and the incorrect four-dot answer versus three visible dots remains a model-quality limitation. The later different A04 asset is not proof for that answer. For .281.4, reconcile the overly broad original AC1 with its ORIGINAL documented methods: source RED for B01/B04, and measured contrast/source/component checks plus later accepted C07 screenshot for styling. Preserve the original criterion verbatim in notes; claim no nonexistent pre-fix CSS regression, clean failed operator or full runtime pass. Original descriptions/history and all other criterion texts remain intact. Official CLI records are Done in the worktree; normal staged review/commit/PR publication remains pending. Parents and unrelated live/native criteria remain open.

ADR check: **ADR required: no.** ADR-002/059 govern task tracking/editor use; ADR-025/030 preserve provider and egress boundaries. This work validates existing contracts and publishes reviewed evidence without establishing a new durable architecture or repository gate. Accepted ADR rationale remains unchanged.
