---
id: TASK-17900
title: 'Remediate retro Important findings for Admin, Billing, Orgs, DSR, Usage, and
  Webhooks (#4698, #4693, #4692, #4686, #4684, #4664, #4661)'
status: Done
labels:
- retro-review
- admin
- authnz
- billing
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Batch remediation of 12 live Important findings from retroactive Carbon code reviews of Admin/Billing/Orgs/DSR/Usage/Webhooks PRs #4698, #4693, #4692, #4686, #4684, #4664, and #4661. ADR required: no (targeted bugfixes within existing Admin/AuthNZ contracts).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Fix admin usage date validation 422 and test_admin_usage_scope_capabilities schema (#4698)
- [x] #2 Fix admin_orgs_service Watchlists PATCH coercion/500 and test_admin_org_policy_sqlite pool isolation (#4693)
- [x] #3 Make ensure_router_time_indexes a versioned/locked AuthNZ migration (#4692)
- [x] #4 Restore billing_repo list_subscription_analytics exception logging (#4686) and fix incident delivery route postgres markers (#4684)
- [x] #5 Fix DSR intake_scope impersonation & immutable replay comparison (#4664) and admin_settings partial risk_weights/PG upsert/catalog validation (#4661)
- [x] #6 Regression tests and static/security gates pass
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Remediated 12 live Important retro findings across Admin/Billing/Orgs/DSR/Usage/Webhooks PRs #4698 (422 validation on malformed/blank start/end in admin_usage_service & api_keys.user_id in test_admin_usage_scope_capabilities), #4693 (shared Watchlists flag extraction for GET/PATCH parity without 500 & get_db_pool override in test_admin_org_policy_sqlite), #4692 (versioned locked Migration 114 for router time indexes, removing unlocked DDL from ensure_authnz_tables), #4686 (restore logger.exception in billing_repo.list_subscription_analytics), #4684 (split sqlite/postgres tests in test_incident_delivery_routes with pytest.mark.postgres), #4664 (include impersonation/impersonated_by in DSR intake_scope & immutable _intake_notes_v1 replay comparison), and #4661 (preserve saved risk_weights on null/invalid/inf partial updates, PG None-vs-{} parity & upsert in admin_settings_repository, and admin_settings validation in postgres_auth_catalog). Verified with 28 targeted pytest tests, ruff, ruff/mypy ratchets, suppression guard, Bandit (0 new findings), and EOF check. ADR required: no.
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
