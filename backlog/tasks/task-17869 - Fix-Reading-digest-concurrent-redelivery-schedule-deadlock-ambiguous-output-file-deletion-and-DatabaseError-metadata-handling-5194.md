---
id: TASK-17869
title: Fix Reading digest concurrent redelivery schedule deadlock, ambiguous output
  file deletion, and DatabaseError/metadata handling (#5194)
status: Done
labels:
- bug
- collections
- reading-digest
- retro-review
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Retroactive review follow-up remediating Critical and Important defects in PR #5194. ADR required: no (bugfixes within existing Reading digest job and Collections output contracts).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Preserve canonical active last_run_at via atomic start_reading_digest_run so concurrent duplicate deliveries never deadlock schedule in last_status=running or falsely mark a succeeded run as error (#5194 C1)
- [x] #2 Do not unlink a potentially committed output file when post-insert reread also raises DatabaseError (AmbiguousOutputRegistrationError, retryable=True) (#5194 I1)
- [x] #3 Include DatabaseError in _READING_DIGEST_NONCRITICAL_EXCEPTIONS and defensively parse legacy/malformed metadata_json in _digest_result (#5194 I2/I3)
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Fixed #5194 Reading digest concurrent redelivery schedule deadlock, ambiguous output file deletion, and DatabaseError/metadata handling: added atomic start_reading_digest_run preserving active last_run_at and finish_reading_digest_run matching running/queued/pending; guarded reserved_output_file against unlinking on AmbiguousOutputRegistrationError and losing-candidate OSError; added DatabaseError to _READING_DIGEST_NONCRITICAL_EXCEPTIONS, defensively parsed malformed metadata_json, raised retryable AmbiguousOutputRegistrationError on reread DatabaseError, and checked find_reading_digest_output before marking schedule error. Verified with test_retro_reading_digest_critical_fixes.py + test_output_publication.py (26 passed, 22 PG-skipped) + 0 new ruff/mypy/guard/bandit findings. ADR required: no.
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
