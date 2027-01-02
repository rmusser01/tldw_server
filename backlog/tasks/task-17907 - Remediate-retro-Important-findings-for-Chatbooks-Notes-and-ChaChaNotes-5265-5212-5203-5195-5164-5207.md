---
id: TASK-17907
title: 'Remediate retro Important findings for Chatbooks, Notes, and ChaChaNotes (#5265
  #5212 #5203 #5195 #5164 #5207)'
status: Done
labels:
- retro-remediation
- chatbooks
- notes
- chacha-db
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remediate 14 live retroactive code-review Important findings across 6 Chatbooks, Notes, and ChaChaNotes PRs (#5265, #5212, #5203, #5195, #5164, #5207). ADR required: no (targeted bugfixes, transaction/path-validation hardening, and regression tests preserving existing architecture).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 chatbook_export_cleanup.py wraps expire_export and finish_cleanup writes inside db.transaction() so PG connections never stick in INERROR (#5265)
- [x] #2 chatbook_service._finish_export_archive unlinks output_path on BaseException so unreceipted ZIP files never leak (#5212)
- [x] #3 chatbook_format_v1_1 normalizes/rejects path aliases and .. traversal, cleans up duplicate invalid_integrity from verified_files, catches OSError/RuntimeError, and reflects reject_import in compatibility.status (#5203)
- [x] #4 note_title handles punctuation-prefixed/quoted-whitespace titles and negative max_len without empty-string or negative slicing, and notes._build_title_opts honors title_max_len 1..9 (#5195)
- [x] #5 delete_note and purge_deleted_note use savepoint_transaction() to avoid leaking sidecar/Studio deletions on nested rollback (#5164)
- [x] #6 ChaChaNotes_DB.delete_question(hard_delete=True) enforces expected_version optimistic locking and delete_question/update_question catch BackendDatabaseError (#5207)
- [x] #7 All targeted unit tests, ruff/mypy ratchets, suppression guard, Bandit, and pre-push code review pass
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Pre-push review (3f265ac9) fixed all 1 Critical + 3 Important + 3 Minor items: updated test_chatbook_inventory_validation.py alias test to symlink alias, added BackendDatabaseError catch in ChaChaNotes_DB.update_question no-op branch, fixed #5203 test integrity dict shape + unreadable_file coverage, stripped punctuation-only LLM titles in note_title._try_generate_title_llm, added finish_cleanup rollback assertion, cleaned log wording. 29/29 targeted + inventory + note_title + export_size tests passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Remediated all 14 Important findings across #5265, #5212, #5203, #5195, #5164, #5207. 39/39 pytest passed, ruff/mypy ratchets 0 new, suppression guard passed, Bandit 0 changed-line hits.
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
