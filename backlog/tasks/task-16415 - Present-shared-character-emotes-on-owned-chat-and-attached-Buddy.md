---
id: TASK-16415
title: Present shared character emotes on owned chat and attached Buddy
status: Done
labels:
- frontend
- persona-visuals
- chat
references:
- TASK-15084
- Docs/superpowers/specs/2026-12-12-shared-character-emote-buddy-states-design.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implement the reviewed TASK-15084 runtime slice for native Chat and saved Roleplay.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Clean owned character replies and preserve canonical emote metadata on the server.
- [x] #2 Drive portraits from the validated turn and gate Buddy presentation on current, successful receipts.
- [x] #3 Match exact conversation, character, profile and artwork, enforce bounded timing, accessibility and preemption.
- [x] #4 Verify the production paths and controls, document behavior and limitations.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Design in Docs/superpowers/specs/2026-12-12-shared-character-emote-buddy-states-design.md. ADR required: no. Existing ADR-049 history ownership, ADR-046 Live signals and ADR-149 raster fallback continue to govern. Provider tools are future work.
Work based on dev 121f3a9aaf. Temporary implementation plan in IMPLEMENTATION_PLAN_shared_emotes_16412.md.
Renumbered after the dev refresh to leave the upstream PR 4264 record intact.
Refreshed to dev d496037d24. Native Chat and saved Roleplay clean character replies and persist the final mood and UTF-16 emote events with the selected answer. Fresh receipt evidence stays on the transport. The independent Buddy requires an exact current conversation, actor, host and artwork revision. Review fixes cover late artwork on account changes, snapshot fork addresses, animated PNGs with reduced motion and detached Regenerate/Continue recovery. No new provider tool or Persona shell adapter.
Verification passed for 41 focused Python tests including native SSE and saved Roleplay persistence, 802 shared UI tests, and 266 tests each under WebUI and extension Options. Client tests used mounted components with fixture I/O, not a live browser/provider session. Frontend full and strict typechecks passed, as did the import cycle and boundary checks. ESLint reported 607 warnings and no errors across 24 files. Bandit on 12 Python files found only 372 B101 test assertions, zero production findings and no scan errors. Strict MkDocs passed. Both repository publication parity tests failed on 28 untouched upstream files. A clean export matched both copies of the Buddy guide byte for byte. Left unrelated docs out of this change.
The standalone packages/ui typecheck still reports 34 errors in 17 unrelated test files. Its diagnostics match the pre-feature baseline byte for byte. Backlog ID check and staged diff check passed. The final dev fast-forward only changed two unrelated UX planning documents.
Renumbered for PR #5056 because the earlier queued Chat repair #5055 already uses TASK-16414. Applies ADR-084 without changing the implementation. All nine changed UI suites passed with 411 tests. Shared UI ESLint passed and the Python review found no new Ruff or non-assertion Bandit findings.
PR #5056 review. Qodo reported exhausted credits. Independent review and re-review covered owned snapshot admission, assistant-only emote retention in native forks, stale reply rejection, and mounted sender-to-portrait, stage and Buddy rendering. The requester waived only the human-written Change summary for #5056. Verification passed for 121 focused server cases including SQLite and PostgreSQL admission, 451 selected backend cases excluding PostgreSQL, and 268 tests in each of shared UI, WebUI and extension Options. The suites overlap. Frontend typecheck passed. Standalone UI still has 34 unrelated test diagnostics. No ESLint errors or production Bandit findings. Follow-up for the edit contract remains. Shortening text past a retained emote offset can prevent a strict fork. Edits currently require unchanged metadata, and a row version alone cannot prove which field changed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Implemented the shared character emote and independent Buddy runtime from TASK-15084. The server stores clean character replies with expression metadata, and the current portrait follows the selected expression. Only a newly saved, still-selected reply can trigger a brief matching Buddy reaction. Documented the feature and verified both UI configurations. Repository-wide docs drift and existing shared UI test type errors are recorded above.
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
