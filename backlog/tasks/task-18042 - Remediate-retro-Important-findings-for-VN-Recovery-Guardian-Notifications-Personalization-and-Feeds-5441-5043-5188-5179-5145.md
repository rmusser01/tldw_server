---
id: TASK-18042
title: 'Remediate retro Important findings for VN Recovery, Guardian, Notifications,
  Personalization, and Feeds (#5441 #5043 #5188 #5179 #5145)'
status: Done
labels:
- retro-review
- bugfix
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remediate live retroactive code-review Important findings from PRs #5441, #5043, #5188, #5179, and #5145. ADR required: no (bug fixes, transaction/locking safety, and error-mapping hardening within existing modules).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Fix #5441 VN cleanup checkpoint_removal wiring, cast_json guest ref retirement, and require_delivery()
- [x] #2 Fix #5043 family_wizard DuplicateUserError retry/race recovery, RegistrationError HTTP mapping, and Guardian_DB legacy invite guard
- [x] #3 Fix #5188 notifications SSE non-transient DB error loop, _ACTIVE_SNOOZE_OWNERS join/enabled filter, and timeout done framing
- [x] #4 Fix #5179 PersonalizationDB write-lock scope, purge dedupe_key collision, and PG non-numeric user_id owner-key parity
- [x] #5 Fix #5145 PG watchlists_is_feed DDL removal, post-commit job history guard, PG row lock/delete race, and out-of-range job_id 409
- [x] #6 Regression tests, ruff, mypy, Bandit, static_lint_suite, suppression guard, and pre-push review pass
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no (targeted bugfixes, indexes, error mapping, and tests inside existing module contracts). Verified 85 passed / 7 PG-skipped pytest, ruff 0 new, mypy 0 new, Bandit 0 HIGH/MED, static_lint_suite 117/117, suppression guard passed, 0 touched ratchet hits.
Neon review fixes: merged origin/dev and updated Guardian test USER_DB_BASE_DIR setup, replaced undocumented NOTIFICATIONS_STREAM_MAX_CONSECUTIVE_ERRORS env read with constant (clears env_read and env_vars_docs ratchets), patched CollectionsDatabase directly (0 endpoint monkeypatches), constructed WatchlistsDatabase directly (clears TQT stub_injection), hardened _ensure_postgres_feed_predicate_function against PG >= 16 and DatabaseError/unique_violation, avoided live PG pool creation in resolve_collections_owner_user_id and exported it in __all__, guarded bool in VNAssetPacks_DB cast_json check, updated test_notifications_sse and test_personalization_endpoints for new signatures/error hooks, and added SSE timeout and suppressed-reflection tests.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Remediated all Important retroactive review findings for PRs #5441, #5043, #5188, #5179, and #5145 with regression tests and full static/security verification.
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
