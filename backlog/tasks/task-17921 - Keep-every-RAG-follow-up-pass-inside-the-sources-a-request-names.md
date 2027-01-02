---
id: TASK-17921
title: Keep every RAG follow-up pass inside the sources a request names
status: Done
created_date: 2026-12-25 22:04
labels:
- rag
- backend
- bug
priority: high
updated_date: 2026-12-26 15:19
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A unified RAG request can name its sources with include_media_ids and include_note_ids. The main search respects them, but the HyDE merge, the query rewrite loop, the numeric retry and per-claim retrieval search the owner's whole library, so an answer can use or cite documents the user excluded. The agentic pipeline has the same gap: naming only notes still searches all Media (and the reverse), and its numeric retry ignores the selection.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 HyDE merge, query rewrite loop, numeric retry and per-claim retrieval return only named Media and Notes when a request names sources
- [x] #2 Agentic requests search only the source types whose items are named, and the agentic numeric retry stays inside that selection
- [x] #3 An empty list beside a named list of the other kind never widens the search to the whole library
- [x] #4 Requests that name no sources make the same retrieval calls as before; golden changes contain only the added scope arguments
- [x] #5 Each case has a test with an excluded matching document that failed before the fix
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no
ADR path: N/A
Reason: applies the existing named-source rule (resolve_sources plus the retriever ID allow-lists) to passes that missed it. No new durable rule, interface or storage decision.

Changes
- Each follow-up retrieval call now passes the include lists it left out: HyDE merge, query rewrite loop, numeric retry and per-claim retrieval.
- The agentic contract narrows its source types to those with named items, and its numeric retry runs only when Media is in that plan, with the named Media IDs.
- An empty list keeps its existing meaning: both lists empty (the WebUI default) is the whole library; one empty beside a named list searches only the named kind.
- Behaviour change to note: an agentic request with sources=["notes"] no longer does a Media numeric retry.

Verification (2026-12-25, macOS, heavily loaded machine)
- test_followup_pass_source_scope.py: 26 of the first 42 cases failed before the fix, each by returning an unselected document. All 43 pass now; the 43rd (notes-only agentic retry, added in review) also failed on the base.
- Golden: only six added allowed_media_ids / allowed_note_ids keys, all null, in G05 and G14.
- tests/RAG_NEW and tests/RAG, same order on base and branch: the same 3166 tests ran. Base had 1 failure, branch had 5, none in common. All five branch failures passed alone. Four were the Hypothesis "input generation is slow" check, which the base also hit when rerun; the fifth was a child process that had not exited in time.
- Other suites importing the changed modules: one failure, test_apply_synced_document_content_update_updates_media_creates_version_logs_sync_and_refreshes_fts, identical on base.
- Ruff, the mypy and Ruff ratchets and the suppressions guard report nothing new; Bandit has no findings on the five changed source files.
- Function-size, layering and DB-import guard tests have failures that also exist on the base; none names a function changed here.
- Independent Opus review: ready to merge. Its three minor findings are fixed.

Known skips and follow-ups
- Not run against a live server or a real model; model calls are stubbed in the tests.
- POST /api/v1/rag/batch silently drops include_media_ids, include_note_ids and collection_id, so a scoped batch searches the whole library.
- post_generation_verifier.py uses a stand-in DataSource. If it is repaired, it must receive the include lists.
CI lists (2026-12-26): the new test file was missing from the required rag-pipeline job's lists, so test_rag_pipeline_gate_lists_every_pipeline_test_file failed on this branch. It is now in path_classifier.py, backend-required.yml (both lists) and full_suite_shards.yml. The 314 CI workflow contract tests and the shard coverage check pass.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
RAG follow-up passes (HyDE merge, query rewrites, numeric retry, per-claim retrieval) and agentic requests now stay inside the Media and Notes a request names. Requests that name no sources make the same retrieval calls as before. Covered by 43 tests on real SQLite databases with an excluded matching document in each scope case.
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
