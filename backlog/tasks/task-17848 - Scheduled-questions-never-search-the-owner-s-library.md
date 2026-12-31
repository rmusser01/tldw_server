---
id: TASK-17848
title: Scheduled questions never search the owner's library
status: Done
labels:
- scheduled-tasks
- rag
- bug
updated_date: 2026-12-31 21:59
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A scheduled Recurring Question always answers "No matching sources found", even when the owner's library holds a matching document. The default RAG executor runs the pipeline without a user or any database, so nothing is searched. The existing tests inject an executor and miss this. The worker knows the owner and must run the search in that owner's scope, on the owner's databases, and fail when the owner is missing.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A scheduled question finds a matching document, note and chat in its owner's library through the default executor
- [x] #2 A question never returns another owner's documents, and a run without a valid owner fails instead of using another user or a shared database
- [x] #3 The search uses the owner's databases on SQLite and on shared PostgreSQL storage
- [x] #4 The nightly RAG quality evaluation is checked for the same defect and the decision is recorded
- [x] #5 A scheduled question run on a live local server finds a document
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. The change restores documented behaviour (phase 4c design) and reuses the existing owner-scoped database access; it sets no new lasting rule.

Cause: the default executor called the RAG pipeline without a user or any database, so no source was searched. The run now opens the job owner's media and ChaChaNotes databases inside that owner's scope. A missing or invalid owner fails with owner_missing and is not retried.

Found while testing and fixed: (1) a repeated question returned the previous run's cached result, so new documents were missed: caching is off for these runs; (2) findings showed the title media_db and an empty passage; (3) a quota or moderation refusal of an optional answer lost the evidence and was retried.

Nightly RAG quality evaluation (services/quality_eval_scheduler.py): not changed. It also searches no database, but it has no owner or library setting, and its sample questions are about the tldw_server project. Giving it a library needs a product decision about whose library it reads. A query without a verification result counts as fully faithful (1.0). It is off by default.

Live check on a local server (SQLite, separate scratch databases): an uploaded document was found by a manual run in evidence-only and in optional mode. The worker starts only when SCHEDULED_TASKS_RECURRING_QUESTION_WORKER_ENABLED is true and config.txt lists scheduled-tasks-recurring-question under [API-Routes] enable; with the variable alone, runs stay queued.
Opus review of 6521a61fa2f: no critical, 3 important and 8 smaller findings; owner isolation held on SQLite and PostgreSQL.
Fixed: a canned text after a failed model call was stored as a real answer, also when an answer was required; scope limits the search cannot apply (collections, tags, saved searches, source types, dates, workspace, advanced filters) were ignored and are now refused, at preview and for stored definitions; the passage shown is the one that matches; the reason for a missing answer is shown; source refs carry the source's own ID and type; a job whose owner is missing or differs from its payload is refused without retry; the guide names the two settings the worker needs.
Follow-ups: relevance of findings (TASK-17846), nightly evaluation (TASK-17847).

Known limits: answers use the server's provider keys, not the owner's own. A definition saved earlier with mode all_searchable_library had its limits dropped at that time, so they cannot be detected now.

Tests that fail with and without this change on dev a42e04542c8: 3 in test_scheduled_task_automation_service.py, 2 in test_scheduled_task_execution_certification.py, 1 in test_scheduled_task_recurring_question_scheduler.py, and 2 in test_function_size_ratchet.py for functions not touched here.
Second Opus pass on c2669291d25: 2 important and 3 minor findings, all fixed. The passage picker now weighs words by length and rarity, handles plurals, Turkish and Chinese, and takes 0.25 s instead of 20 s in the worst case measured (5 MB text, 300-word question). The guide names the scheduler setting. A stored limit is named in the failure text. TASK-16398.4 notes that workspace scope is not searchable yet.
Older bug fixed on the way: editing an all_searchable_library question always failed, because the editor sends back the stored resolved_sources field and the server refused it.
Renumbered from TASK-17831 on 2026-12-24, because the workspace vector indexing branch already uses that number.
Final checks on the last code commit: the owner-library, scope, adapter and worker files 71 passed, including PostgreSQL; other scheduled suites and startup pollers 332 passed with the 6 failures listed above; pre-commit, ruff and mypy ratchets and Bandit exit 0; static suite 117 passed; the layering test has 3 failures from dev code.
Live check on a local server (SQLite, scratch data): an empty library gave no finding; after adding a document a manual run found it and gave llm_unavailable as the reason for no answer, since no model was set up; a question limited to a collection was refused; the stored question passed the edit preview; the scheduler started a run by itself and it found the document.
Commit ids in these notes are from before the commit messages were changed to the new task number; the contents are the same.
2026-12-27, merge with dev (23e8606b746): both sides had tightened the owner check. The job's stored owner alone counts (dev), and a wrong or missing one ends the job for good with owner_mismatch or owner_missing, which the failed job now also stores as its error code (this branch). Review fixes in the shared number check when it is set to retry: a second model call that fails, hits the daily limit or returns the canned fallback text no longer replaces the first answer or its documents, and a real second answer brings its own provider, so a scheduled question no longer discards it.
2026-12-31, merge with dev (1c56dfda1b5): dev had added a second retry path to the shared number check, used when knowledge strips are on. It now follows the same rule as the other one: a second model call that hits the daily limit or returns the canned fallback text no longer replaces the first answer, and a real second answer brings its own provider.
Review of that merge: both retry paths now share one helper that decides whether a second answer counts. A typed provider error (for example 429) or a blank second answer keeps the first answer too, and an adopted second answer brings its own provider, token count, documents, citations and number check. A content-policy refusal of the second call still ends the request, like everywhere else in the pipeline.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Scheduled questions now search the library of the person who owns them: their documents, notes and chats, on SQLite and on shared PostgreSQL. A run without a valid owner fails and never uses another user's or a shared database. A failed model call is no longer stored as an answer, scope limits the search cannot apply are refused, findings show the matching passage, and an all-library question can be edited again. Open: any matching text still counts as evidence (TASK-17846), and the nightly RAG quality evaluation searches nothing (TASK-17847).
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
