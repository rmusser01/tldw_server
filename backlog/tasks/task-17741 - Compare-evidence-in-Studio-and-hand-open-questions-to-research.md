---
id: TASK-17741
title: Compare evidence in Studio and hand open questions to research
status: Done
labels:
- research-workspace
- studio
dependencies:
- TASK-17738
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Stage 4 of the Disagreement Explorer. The owner opens a private comparison from Studio or from a contested ledger row, sees every selected source including silent and skipped ones, corrects the result, and can start research on what is still open. The screen stays hidden while the server switch is off.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Studio offers Compare evidence only when the server says comparisons are on, and nothing runs before the owner has seen the sources, skipped inputs and the number of model calls.
- [x] #2 An open comparison shows exact quotes with their location, limitations, unknown scope, suggested and reviewer labels, and keeps the full source count under every filter.
- [x] #3 Split, merge, relabel, dismiss, undo and the note survive a reload, a rejected change keeps the typed text, and a newer version asks for a fresh decision.
- [x] #4 Removing a source, switching account or switching workspace hides the protected details at once, and a late reply is dropped.
- [x] #5 Canceling the research preview sends nothing, and confirming starts exactly one source-only run after the comparison and its sources are checked again.
- [x] #6 The request guard refuses other methods, extra parameters and longer paths.
- [x] #7 The workflow passes in Chromium at 1440 by 900 and 360 by 800 with the keyboard and without horizontal page overflow, and against a real server with a stub model.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The implementation notes are in the plan, under Stage 4. The owner guide is Docs/Guides/Research_Workspace_Compare_Evidence.md.

Tests:
- Screen, client and entry tests: all pass, 35 of them for the screen itself. Each behavior was tested first, except the reset on a workspace switch: it already worked, and its test was checked by breaking the code.
- Server: 106 capability, output worker and export tests passed before the review fixes. The 15 changed test files of the branch passed again after them, on Python 3.12.
- Browser, against a production build: 12 of 12 pass. The main workflows run at 1440 by 900 and 360 by 800.
- Real server with its own worker, SQLite and a stub model: the whole job passes at both sizes, also with a stopped run started again and two lost status checks. The scripts are not in the repository.
- Strict types, ESLint, import cycles, Ruff and Bandit report nothing new.
- 19 neighboring Studio test files: 17 pass. StudioPane.stage2 and StudioPane.stage3 had 21 and 23 failures in two runs on a very busy machine, mostly time limits. The code from before this task fails the same way (27 in one run). All 32 tests that failed in any run pass on this code when the time limits are raised.

Independent review: nothing critical, five important problems, all fixed with a test that failed first. They were a stopped run that could not be started again, one lost check that hid a paid run, typed text lost when a note was saved or an unrelated source changed, and no focus on an opened comparison. Five smaller ones are fixed too: a newer note was overwritten unseen, Compare again stayed on an old version, a slow health check hid saved comparisons, the worker warning could be masked, and lost access after a run left findings on screen. The rest is in TASK-17740 and TASK-17742.

run_local_ci.py --fast stops on this machine for two reasons that are not in the branch. It uses Python 3.11, where itertools.batched is missing, and its parallel tests use up the lock space of the shared PostgreSQL. Its Bandit step also reports the old subprocess import in DB_Backups.py. Its other steps pass.

Not done here:
- No real model has been measured, and the five-person check has not taken place (step 4.6 of the plan). The switch stays off.
- PostgreSQL was not part of the browser runs. The Stage 3 tests cover the store there.
Branch review 2026-12-23 (Fable): the comparison screen and source drawer findings are fixed, each with a test that failed on the old code. The drawer opens at the cited passage through the preview route's new start_char, and notices stay in view.
Pre-PR checks 2026-12-23: dev's credential allow-list for sources/status is restored and the research preview reads readiness with an ordinary request. Owner check, private no-store and refusals moved to API_Deps/workspace_owner_deps.py. The pair rules no longer load RAG or database code at import. Live check at 1440 and 320 px: focus returns after Approve, Cancel and Hide history; the saved table no longer covers the ledger header on a short screen.
Second review: a selected source that is missing, in the trash or not the owner's gives the reason source_unavailable. A background read keeps the outcome of the last action but drops a reason that no longer applies. The evidence drawer clears private text when the account changes, and Expand stops at the longest text.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Studio and contested ledger rows offer a private comparison of the selected sources. The owner sees sources, skipped inputs and the number of model calls before anything runs. They can correct the result with a reason, undo, keep a note, and start one research run after confirming its text. Everything is hidden while the server switch is off, which is the default.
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
