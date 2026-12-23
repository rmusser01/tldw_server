---
id: TASK-17771
title: Stop two test suites leaking state into later tests
status: Done
labels:
- tests
- backend
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
In one pytest process, the VectorStores integration conftest keeps CHROMADB_FORCE_STUB, TEST_MODE and settings USER_DB_BASE_DIR changed until the session ends, and the Sync library/backend fixtures leave the content scope at user 101 after a PostgreSQL case because migrated_runtime restores its scope last. Unrelated Claims and DB_Management tests then fail. Restore both at the source, in test code.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 test_claims_cluster_rebuild_jobs_e2e.py passes after test_existing_media_embedding_imports.py with -p no:randomly
- [x] #2 test_claims_fts_triggers.py passes after test_research_studio_file_exchange.py with -p no:randomly, and the content scope is unset after each PostgreSQL case
- [x] #3 The VectorStores integration and affected Sync suites pass alone and still use the stub or scope they need, with no test skipped or loosened
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Root causes: (1) vectorstores_isolated_env was session-scoped, so its env outlived the package; the root conftest also clears the settings cache after every test, so its temporary USER_DB_BASE_DIR only covered the first test. (2) Two Sync fixtures entered scoped_context(101) and then requested migrated_runtime, which enters its own scope; pytest finishes the requesting fixture first, so migrated_runtime's reset ran last and restored 101.
ADR required: no. Test fixtures only, no architecture or public contract change.
Verification (-p no:randomly, private PostgreSQL 18): reproduction 1 with RUN_JOBS=1 40 passed; reproduction 2 16 passed; VectorStores integration 71 passed plus 6 pgvector cases on a pgvector server; affected Sync files passed with the content scope unset after every test. test_research_studio_exchange.py::test_postgres_runtime_cannot_read_another_owners_studio_records errors in teardown at the PostgreSQL default max_locks_per_transaction, on origin/dev too; it passes at 512. Some runs used --timeout=1500 because the machine was heavily loaded.
Bandit: test-only change; one new B101 (a test assert), nothing else. Documentation: none needed.
Guard coverage: singleton_guard is opt-in and CI enables it only in test-order-shuffle-nightly.yml (Embeddings_isolated, RAG and Infrastructure lanes, warn mode), so it does not watch tests/Sync in CI.
Review follow-up: removed the fixture's redundant init_db call, since every vector_store_batches_db function initialises its own database.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
vectorstores_isolated_env is now function-scoped and restores env and settings through monkeypatch. The Sync library and backend fixtures request migrated_runtime before entering their own scope. singleton_guard now watches the content scope, with a test.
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
