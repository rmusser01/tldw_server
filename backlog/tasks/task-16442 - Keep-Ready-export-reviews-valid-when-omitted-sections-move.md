---
id: TASK-16442
title: Keep Ready export reviews valid when omitted sections move
status: Done
labels:
- audio-studio
- bug
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Ignore omitted section positions and order-only renumbering when comparing Ready export inputs. Preserve stale review protection for included sections.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Moving an omitted section preserves review validity when included inputs and relative order are unchanged.
- [x] #2 Changes to included order, content or Ready audio reject stale submissions.
- [x] #3 Exercise both paths in the local pilot and verify exported audio.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR assessment: ADR-157 governs section audio and Ready exports. No new ADR needed for a review comparison fix. Plan: reproduce through API, narrow the digest, verify in two browser sessions.
The new omitted-order API regression initially returned 409 instead of 202. The fix compares ordered included inputs and sorted omissions while retaining the admission revision on the job. Updated Docs/Audio_Studio.md and Docs/Design/2026-12-10-audio-studio-audiomass-fork.md under ADR-157. The Ready export API and worker suites passed 42 tests including SQLite and PostgreSQL. Ruff lint, changed-block format checks, git diff --check and Bandit passed.
All 42 targeted tests ran with no skips or blockers.
Replaces TASK-16440 on #5100 because #5103 first committed a different task under that ID at b813b34515. No code change. The combined verification with #5099 passed 33 checks, with no new Ruff or Bandit findings.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Two-session local verification accepted the unchanged C to B review on the first submission after moving omitted A. The downloaded WAV matched 3.5 seconds of C and B sample for sample. Reordering included sections returned HTTP 409, preserved the omission and created no job. Restored project order and verified Ready choices and all 14 prior exports.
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
