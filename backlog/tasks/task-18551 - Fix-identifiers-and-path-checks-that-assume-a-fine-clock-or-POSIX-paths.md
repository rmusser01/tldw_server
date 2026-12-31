---
id: TASK-18551
title: Fix identifiers and path checks that assume a fine clock or POSIX paths
status: Done
labels:
- backend
- windows
- security
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Review of release PR 5884 found further cases of the bugs that broke Windows CI. MCP WebSocket connection IDs and workflow step run IDs are built from the wall clock, which advances about every 15.6 ms on Windows, so two can be equal. Relative model filename checks use the host's path rules and accept rooted values on Windows. The chat error sanitizer hides only POSIX paths.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Two MCP sockets with the same client ID opened in one clock tick are both registered and both release their per-IP slot.
- [x] #2 A workflow step that repeats within one clock tick stores one row per execution in execution order, in start_run and continue_run.
- [x] #3 Model filenames and Hugging Face shard names that are rooted, drive-qualified or contain a parent segment are rejected on every host.
- [x] #4 Windows drive, UNC and extended-length paths are removed from client-visible chat error text.
- [x] #5 Each fix has a test that fails before it.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. These are bug fixes inside existing contracts and set no lasting rule. The Chroma query retry on an evicted index is not included: StorageSession.reopen and GuardedCollection.reopen_storage exist only on the release branch, so it waits for the main-to-dev sync.
Review follow-up: the step run ID carries its tick before the step name, the latest/last failed/last completed lookups break ties by ID, and the orphan reaper's bound is inclusive. The step ID in endpoints/workflows.py stays, since it names one step of a brand-new run. The llama.cpp supervisor already checks allowed folders when it saves a profile, so only the relative-name rule could be bypassed.
Accepted trade-off: folder names may hold spaces, so the chat redaction runs from a Windows path to the next character a path cannot contain and can hide some following words. Escaped text such as \\alpha\\beta is treated as a UNC path.
Verification: affected suites run locally, Ruff and mypy ratchets show nothing new, Bandit 0 findings. Not run on Windows; PostgreSQL tests skipped locally. Two tests already fail on dev: test_runner_and_api_import_without_fcntl (PR 5886 fixes it) and test_prompts_database_transaction_uses_begin_immediate (the test skips the constructor). No user documentation covers these internals.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
MCP connection IDs are random and workflow step run IDs always advance, so neither can collide within one clock tick, and step rows with equal times sort by execution. Model and shard filenames use one check that rejects rooted, drive-qualified, UNC and parent-segment names on every host. Chat errors hide Windows paths. The Chroma reopen retry waits for the main-to-dev sync.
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
