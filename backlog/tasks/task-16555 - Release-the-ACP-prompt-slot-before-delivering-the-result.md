---
id: TASK-16555
title: Release the ACP prompt slot before delivering the result
status: Done
labels:
- acp
- runner
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
An immediate second prompt can be rejected as already active after the client has read the first result. Retain the downstream settlement boundary and make the successor eligible before sending the reply.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A prompt submitted after the previous response can run even if the upstream writer has not returned yet.
- [x] #2 Cancellation waits for actual downstream settlement. Generation checks, permissions, concurrent sessions and cleanup remain covered.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Docs/ADR/140-chat-horizon-3-acp-d5-transport-execution-host-and-agent-workbench.md governs existing nonblocking transport and cancellation. Plan 1. Reproduce with local pipes. 2. Settle the operation before sending its result, preserving cleanup and stale-generation guards. 3. Repeat the concurrency and race tests, verify the full Go module and trial #5576.
All three stages complete. A writer that delivers the reply and waits reproduced rejection of the immediate successor on dev. The operation now retires after the downstream result or error and before the peer can read the response. Existing cancellation still waits for downstream settlement. Ran the successor, generation and permission tests 40 times each on this branch and with #5091 and #5576. Full module tests, go vet, gofmt and both full race suites passed. The combined archive initially lacked the bundled runner configuration. Including that file from its own tree fixed the config test. No external prompts. No change to public protocol or setup. Bandit has no Python changes to scan.
After #5094 landed, the bounded worker publishes the response returned by handleSessionPrompt. Its deferred cleanup retires the operation first. Kept the production runner unchanged. The prior test failed when the handler returned the successful reply. The adapted test writes through the upstream connection and verifies that a second prompt can start while the first write is still blocked. Joined both writes and checked both reply IDs. Passed 50 race repetitions of successor and cancellation tests, 231 module race checks, vet, formatting and Linux arm64 guest compilation. No Python changes. ADR-140 remains applicable.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The runner in #5094 releases the completed prompt before its caller writes the response. This regression test exercises that handoff with a blocked writer and checks that the next prompt succeeds. The runtime is unchanged.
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
