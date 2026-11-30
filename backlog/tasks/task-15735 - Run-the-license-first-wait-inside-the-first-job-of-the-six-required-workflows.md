---
id: TASK-15735
title: Run the license-first wait inside the first job of the six required workflows
status: In Progress
labels:
- ci
- license-first
- merge-queue
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The GitHub account's hosted-runner pool is shared and often saturated, so every serial job hop in a workflow pays a full queue wait. Each of backend-required, frontend-required, security-required, e2e-required, coverage-required and pre-commit starts with a separate await_license job (and an admission job that is unreachable since the workflow_run trigger was dropped on 2026-09-26, commit 6dc0d9d14e). The 65 await_license jobs of one day used 3 runner-minutes in total (median 3 s) but each cost one extra queue wait. Move the license wait into the first real job (changes, or run-pre-commit) through one shared composite action, keeping the ordering guarantee, the outputs consumers read, the failure and skip behaviour, and the required check names.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The six workflows have no await_license or admission job; the license wait runs inside changes (run-pre-commit for pre-commit) through .github/actions/license-first-gate
- [x] #2 No step or job downstream of the wait runs before the license audit passes when LICENSE_FIRST_CI_ENABLED is true; with it off the wait passes at once, as before
- [x] #3 Required check names and red/skip outcomes are unchanged; contract tests pin the new shape
- [x] #4 license-first-await.yml delegates to the same composite action, so the polling script exists once
- [x] #5 tldw_Server_API/tests/CI and tldw_Server_API/tests/lint pass apart from known local-only failures
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Shared gate: .github/actions/license-first-gate (composite action, input enforce, output license_passed). It is the only copy of the polling script; license-first-await.yml now sparse-checks-out the action and runs it, for the 23 workflows that still wait in an await_license job. license-first-admission.yml is unchanged: those 23 workflows still call it, although its job is skipped in every one of them (no workflow delivers workflow_run any more).
In backend-, frontend-, security-, e2e- and coverage-required the wait is step 2 of changes (after the checkout the action is read from), every later step of changes runs only if steps.license.outputs.license_passed == 'true', and changes exposes license_passed. Jobs after changes that do work require needs.changes.outputs.license_passed == 'true'; the required gates keep running and refuse in their first step when github.event_name == 'pull_request' && needs.changes.outputs.license_passed != 'true'. Required check names are unchanged. pre-commit's run-pre-commit reads the action from a sparse checkout of github.sha into .license-first-gate, because the PR head it checks out next may predate the action; its timeout rose from 10 to 30 minutes to hold the 20-minute wait.
The admission jobs were removed, not merged: they ran only on workflow_run, which none of the six workflows has triggered on since 6dc0d9d14e (2026-09-26), so they were always skipped. With them went the dead detect_admitted steps and needs.admission references. merge_queue.py depends on neither job name (it reads required check names and workflow runs); only two comments changed.
Known differences: when the license does not pass, changes (and run-pre-commit) now ends green with the gate's ::error:: annotation instead of skipped; the required gates are red as before. A failed-jobs re-run still keeps the old negative verdict, as with await_license.
ADR assessment: no new ADR. This moves the license wait without changing the license-first configuration ADR-106 keeps, or the queue contract of ADR-063.
Verification (2026-11-29, local): tldw_Server_API/tests/CI 1382 passed, 6 skipped (origin/dev 0cb8fe10f7: 1374 passed, 6 skipped; both with the venv's python on PATH, since four tests shell out to python). tldw_Server_API/tests/lint 557 passed, 1 failed, the same known local-only test_each_chat_module_imports_first_in_a_fresh_interpreter[...endpoints.chat] as on origin/dev. actionlint 1.7.12 with shellcheck 0.11.0 clean on all workflows; shellcheck clean on the action's script. A scratch simulator evaluating every job and refusal condition of origin/dev's and the new six workflows over 288 scenarios (event, LICENSE_FIRST_CI_ENABLED, verdict pass/negative/crash, detection ok/failed, base main/dev) found no difference in gate outcome, downstream jobs run, or first-job steps executed.
Bandit: bandit -q -r Helper_Scripts/ci/merge_queue.py reports nothing (only comments changed there); the rest is workflow YAML, a composite action and tests.
pre-commit's own outcome changed (it is not a required check), correcting the simulator note above, which compared steps run but not that job's conclusion: when the license wait does not pass, run-pre-commit was skipped and now runs; it ends green with the gate's ::error:: on a negative verdict, and red when the wait crashes or times out.
Review follow-up (2026-11-29): the required gates' license refusal now reads CHANGES_RESULT. A changes that ended before the wait reported (failed checkout, lost runner, crashed or timed-out wait) is reported as change detection not finishing, not as a licence failure, even with LICENSE_FIRST_CI_ENABLED unset; both stay red, and the refusal if is unchanged. Run pre-commit has a step timeout of 10 minutes, so the hooks keep their old cap inside the job's 30. Docs and comments now say the wait is the second step, after the checkout it is read from.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
backend-, frontend-, security-, e2e- and coverage-required and pre-commit no longer start with an await_license job (or the always-skipped admission job): the license wait is the second step of their first job, through the new composite action .github/actions/license-first-gate, so each workflow saves one runner-queue wait. Ordering, outputs consumers read (now needs.changes.outputs.license_passed), red/skip outcomes of the required gates and their check names are unchanged. license-first-await.yml now runs the same action, so the polling script exists once; license-first-admission.yml is unchanged and still called by 23 workflows. Not pushed: the parent session reviews and pushes.
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [x] #1 Acceptance criteria completed
- [x] #2 Tests or verification recorded
- [x] #3 Documentation updated when relevant
- [x] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [x] #5 Final summary added
- [x] #6 Known skips or blockers documented
<!-- DOD:END -->
