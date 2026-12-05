# Native CI reviewed repair batch — 2026-12-04

Backlog: TASK-13260.278.18.83; existing per-unit tasks and frozen review manifests remain authoritative. PR: https://github.com/rmusser01/tldw_server/pull/4264 .

ADR assessment: no new durable architecture decision. This batch preserves per-unit ADRs and accepted rationale; ADR-059 and ADR-084 govern canonical tracking and unique IDs. Task155 remains a held proposal and inactive diagnostic, not an approved production backend.

## Stage 1: Freeze causal source repairs
**Goal**: bind each repair to actual failure evidence and retain original assertions, workloads and applicable budgets.
**Success Criteria**: per-unit RED/GREEN, inverse and independent source/security evidence recorded; cold/provider/skipped limitations explicit.
**Tests**: scoped controls recorded in each unit; no unchanged heavy test replay.
**Status**: Complete

## Stage 2: Verify the combined candidate
**Goal**: validate source and tracking together before publication.
**Success Criteria**: full quality ratchet passes without baseline changes; configured cached hooks pass; all source hashes remain exact.
**Tests**: full5727-file quality scan PASS/no new offenses; scoped syntax/static/Bandit retained; configured cached hooks PASS with zero initializations/installs. Independent final index review belongs to Stage 3.
**Status**: Complete

## Stage 3: Publish all owned work for review
**Goal**: normal commit and exact-fcab-lease fast-forward to existing Native branch/PR, leaving it unarmed.
**Success Criteria**: independent final index review CLEAR; exact reviewed index=committed patch; remote/REST/GQL new head verified; authored PR body unchanged; original stash/backup objects preserved; protected lock/cache/foreign files excluded.
**Tests**: fresh complete publication guards and postpublication census.
**Status**: Complete

Verified publication: normal reviewed commit/push `571df6aab430b9eae2930b51de5125e393a6ddb2`, parent `fcab5ada443c03e904d366677ff4676461fe6624`, tree `9f39e5a4c215971df8f7dbddd05c7f28bfdd7e87`. All92 owned files /1,421,465B are exact reviewed staged=committed patch SHA256 `44f2a07f8e1a0d7e657e6e865d61600b3eea8919bc0e39c9779c6ff4f3a77032`. Independent final-index reviews CLEAR; normal cached checks PASS2.115s with zero initializations/installs. Local/remote/REST/GQL head, individual stash/backup objects, empty index and92working bytes/modes were verified before subsequent owned tracking. No bypass, shared-stash mutation, body rewrite or merge/arming action occurred.

## Stage 4: Qualify the repaired source honestly
**Goal**: obtain actual required/admitted full Native, UX and Jobs evidence at appropriate new heads without retrying unchanged work.
**Success Criteria**: whole configured owners pass; skipped/old-head/local/control-only evidence never substitutes; all original native/cold/provider/release criteria stay open until proven.
**Tests**: source-derived1228nativecells/max223 after exact integration47/SQLite71 partitions; genuine new-head hosted qualification only when ready. Current oldfcab1210-cell run continues without cancellation. Existing current Jobs/E2E and original5ed UX bindings retained only for their exact heads.
**Status**: In Progress

First complete571 PR census:10checks (4queued/4skip/1neutral/1await-license success metadata), seven successful endpoints once/zero retries; Jobs145538306096/run47476649778 queued. Zero actual new-head application jobs are bound. PR remains open, ready and unarmed; authored body outside Cubic SHA256 `34904a703e510fb42026a850bca1d18ee81dd168e27a73028037e6b66fcbc152` is unchanged. Same-RAM CodeRabbit inspection found a skipped review for the nondefault base and generated configuration/promotional content only, with no code feedback or review approval. Oldfcab04:28:52UTC census independently retains823actual Native jobs (not cases),26failures/4cancellations/32running/321queued; those results remain historical tofcab. A newly observed Windows313 embeddings invalid-provider response401 is under investigation; no cause or fix is assumed. Subsequent tracking is not a new source publication.

Known holds: Windows native backend/signature/compiler/P03/ordinary profile and G1-G6; prepared-client fixture does not prove cold construction-inclusive wall-clock compliance; original provider/card/scene inputs remain unavailable; Native4264 merge authority/human Change summary waiver is absent. No source/body/protection/approval bypass.

## Follow-up batch awaiting publication — 2026-12-05

The published571 stages above remain historical publication evidence. The next candidate contains the credential-fixture repair (Task12890), native Notes/Persona ownership partitions and browser workflow registry (Task2234), PostgreSQL JSON binding (Task15721.1374), Prompt Studio request-thread finalizer (Task18.63), document projection fixtures (Task15721.3499), same-task cleanup deadline rewaits (Task18.83.52), sidepanel observer correction (Task18.83.127), and a separate managed-signature prerequisite (Task18.83.155). Per-unit plans and manifests bind their actual RED/GREEN, negative controls and source preservation. All eight units have independent ACTUAL/security review CLEAR: the combined31-file candidate plus the six-file Task155 successor. The latter fixes a confirmed pre-dispatch scratch-retirement defect with actual-main RED2FAIL31PASS to42GREEN(original31+11modeled lifecycle controls), retaining strict unknown-child/identity refusal and all native holds. Final index review, normal cached hooks and publication remain pending.

The combined5731-file quality ratchet passes with no new offenses, unchanged detector/baseline. A read-only preflight found all15 configured hooks cached and healthy in0.129s with zero initializations or installs. Original assertions, time limits, admission, services and security boundaries remain as recorded by each unit. The unpublished workflow derives1240native cells/max223; ownership expansion does not prove hosted fit or execution.

Latest complete oldfcab Native census at06:02:28UTC retains1046 actual successful Native jobs, not cases:1060successful jobs/37failures/7cancellations/6skips/14running/106queued overall. Those results qualify only oldfcab. Current571 retains five actual Jobs SQLite/PostgreSQL/report and critical E2E executions in cached exact-head bindings. No new source publication or full Native qualification is implied by this tracking update. All logs are consumed once; the two new receipts bring the consumed set to38. Windows media/audio has an earlier TTS/test_phoneme_overrides.py failed progress marker but no exact case, finish summary or established cause before cancellation. Ubuntu312 integrations repeats only the two Task3499 fixture assertions. Two summary failures were classified from the same jobs collection with no extra GET/log.

Windows service checkpoint capability (Task15472/ADR105), two browser lease cases, incomplete Windows timeout/failure evidence, original provider inputs, cold/native/ordinary/compiler/P03/P1/G1-G6/product acceptance and new-head hosted qualifications remain OPEN. The managed-signature workflow is only a prerequisite; all native/compiler/production flags remain false. PR4264 remains open/unarmed, with no merge authority or human Change summary waiver and no body rewrite.

Latest complete oldfcab census at06:33:44UTC retains1087 actual Native jobs:1101successful jobs/41failures/8cancellations/6skips/14running/61queued overall. All44consumed logs remain never-refetch. Newly observed reading-digest artifact-count and macOS visual-identity close-spy mismatches remain read-only investigations, outside this repair batch. Four exact-name cancelled-Windows report inventories are complete/empty;0artifact-contentGETs occurred. No unfinished case or historical cause is inferred from an incomplete run.

## Independent security dispositions

Task159 and Task13583 fixed trusted test-AST execution sites are reviewed test-only non-vulnerabilities, with their raw B102 findings retained unsuppressed. Private Task13519 projection.py96 and Task111 projection.py56/71 compile only reviewed fingerprinted named source/control ASTs with exact omissions and fixed inert namespaces; full builtins remain, so these are not untrusted-code sandboxes or general execution waivers. Independent reviewers resolved the exact sites; no finding suppression or baseline growth occurred. Task111 repository scope has36LOW assertion findings and no MEDIUM/HIGH/errors; its two private B102 findings are outside the shipped code. All per-unit security/source limits and actual hosted holds remain binding.
