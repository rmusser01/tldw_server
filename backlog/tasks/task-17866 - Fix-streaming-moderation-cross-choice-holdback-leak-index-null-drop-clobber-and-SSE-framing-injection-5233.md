---
id: TASK-17866
title: Fix streaming moderation cross-choice holdback leak, index:null drop/clobber,
  and SSE framing injection (#5233)
status: Done
labels:
- bug
- security
- critical
- chat
- streaming
- retro-review
- backend
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remediate the 3 Critical and 3 Important regressions found in retroactive code review of PR #5233: stop leaking held-back moderation text across choices when pending_stop_error is latched, handle explicit index:null and remove index clobbering on indexless tool-call alternatives, fix ProviderStreamDecoder split-comment SSE injection, leading-newline SSE bypass, and split non-JSON data delimiter corruption, guard byte-budget helpers and alternative reasoning charging, and gate empty primary-choice persistence. ADR required: no — targeted security and correctness bug fixes within existing Chat streaming and SSE modules.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Moderation-blocked streams clear primary and alternative holdback buffers and never emit held-back text across choices (#5233 C1)
- [x] #2 Explicit index:null does not drop primary choice persistence and indexless tool-call alternatives do not clobber choice index (#5233 C2)
- [x] #3 ProviderStreamDecoder prevents split-comment SSE injection, handles leading-newline SSE chunks, and does not eagerly split incomplete non-JSON data lines (#5233 C3)
- [x] #4 Byte-budget helpers safely guard malformed deltas and charge alternative reasoning, and non-primary-only streams do not persist empty assistant replies (#5233 I1/I3)
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Fixed streaming moderation holdback leak across choices on pending_stop_error, handled explicit null/bool/unhashable choice indexes without clobbering, restricted no-LF control split in ProviderStreamDecoder to str chunks with leading-newline and incomplete-data guards, and verified 30/30 pytest + 0 new ruff/mypy/guard/bandit findings. ADR required: no.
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
