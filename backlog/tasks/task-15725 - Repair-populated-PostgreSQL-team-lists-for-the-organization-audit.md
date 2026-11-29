---
id: TASK-15725
title: Repair populated PostgreSQL team lists for the organization audit
status: Done
labels:
- authnz
- postgresql
- webui
references:
- TASK-15723.554
- https://github.com/rmusser01/tldw_server/pull/3732
- https://github.com/rmusser01/tldw_server/pull/3736
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implement the PostgreSQL team-list repair from TASK-15723.554 in PR #3732. Preserve support for SQLite timestamp strings and nullable fields while serializing PostgreSQL driver datetimes at the shared TeamResponse boundary. Both administrative and self-service listings should return the records their detail endpoints already expose.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Both timestamp fields serialize to the same strings as the detail response, including timezone offsets and fractional seconds. SQLite strings and nulls retain their wire representation.
- [x] #2 A populated authorized admin list and self-service list work with a real PostgreSQL row, retaining their separate response shapes and permission checks.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. The existing team timestamp wire format is preserved. ADR-085 continues to govern membership writes. The three stages are failing model/route checks, a schema correction, and verification using the repository PostgreSQL fixture.
Before the fix, both native datetime cases failed validation and the populated admin route returned HTTP 500 with the repository PostgreSQL fixture. After the fix the two PostgreSQL endpoint tests and seven model checks passed. A separate loopback PostgreSQL 18 server returned the seeded team through both list shapes. Ordinary membership and anonymous controls returned their expected 403 and 401 statuses. Ruff passed on all three Python files and Bandit reported zero findings in the changed schema.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
TeamResponse now serializes driver datetimes at the existing timestamp boundary. Admin and self-service lists match team detail, including timestamp precision and offsets. SQLite text and null values retain their wire representation. No API documentation change was needed.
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
