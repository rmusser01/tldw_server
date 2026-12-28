---
id: TASK-18551
title: Fix identifiers and path checks that assume a fine clock or POSIX paths
status: In Progress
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
- [ ] #1 Two MCP sockets with the same client ID opened in one clock tick are both registered and both release their per-IP slot.
- [ ] #2 A workflow step that repeats within one clock tick stores one row per execution in execution order, in start_run and continue_run.
- [ ] #3 Model filenames and Hugging Face shard names that are rooted, drive-qualified or contain a parent segment are rejected on every host.
- [ ] #4 Windows drive, UNC and extended-length paths are removed from client-visible chat error text.
- [ ] #5 Each fix has a test that fails before it.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. These are bug fixes inside existing contracts and set no lasting rule. The Chroma query retry on an evicted index is not included: StorageSession.reopen and GuardedCollection.reopen_storage exist only on the release branch, so it waits for the main-to-dev sync.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [ ] #1 Acceptance criteria completed
- [ ] #2 Tests or verification recorded
- [ ] #3 Documentation updated when relevant
- [ ] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [ ] #6 Known skips or blockers documented
<!-- DOD:END -->
