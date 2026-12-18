---
id: TASK-16559
title: Redact free text in nested prompt usage sequences
status: Done
labels:
- usage
- privacy
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A usage object mixing token counts and a list of strings can write message text to the usage log. Apply the same prompt redaction to sequence entries before storage.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Free text inside lists and tuples below prompt-like fields is absent from normalized metadata and saved usage rows.
- [x] #2 Numeric counters, unit descriptors, cost calculations and unrelated metadata remain intact.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. ADR-067 governs provider usage accounting. This restores the existing prompt privacy rule without changing accounting or schema. Plan 1. Reproduce on dev and in a persisted row. 2. Redact free text while traversing nested sequences. 3. Check persistence, billing, bounds and the combined changes with #5310 and #5615.
Reproduced both raw and persisted text before the change. Applied the prompt child policy to each sequence entry after the item limit. Moved the persistence assertion into the shared provider fixture to avoid a conflict with #5310. Passed 274 usage, pricing, provider and task checks on dev plus this repair and 300 including the bounds cases in the trial with #5310 and #5615. Ruff and mypy ratchets passed. Bandit had no new issues outside test assertions. Separate Chat executor snapshots failed identically on dev and the draft integration before this patch, with eight existing differences in streamed key order and the cleanup metric. No Chat or schema changes.
Renumbered to avoid a collision with release #5884. Tracked by https://github.com/rmusser01/tldw_server/pull/5882.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Redact free text under prompt-like usage fields even when a sibling counter keeps the container. Numeric entries, unit descriptors, unrelated fields and billing remain intact. Applies at normalization time to new writes only.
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
