---
id: TASK-16464
title: RPG 04 P0 - Dice and check endpoints
status: Done
labels:
- rpg
- P0
dependencies:
- TASK-16463
references:
- Docs/superpowers/plans/2026-12-15-rpg-gameplay.md
- Docs/Design/RPG-gameplay.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Let clients and agents roll dice and resolve checks using the bundled adapters.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 REST and MCP support standard dice, Fate dice and adapter-specific checks.
- [x] #2 Persist results as reviewable or committed roll events and replay retries without rerolling.
- [x] #3 Validate bounds, permissions, stale state and result consistency across transports.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
RPG gameplay roadmap step 4 of 12. Dependencies track the requested delivery order.
ADR required: no. Additive API and MCP operations reuse existing permission, authority and transactional idempotency boundaries. Contracts follow Docs/ADR/069-frontend-api-contract-package.md.
ADR required: no. Additive operations use existing authority policy and receipt storage. ADR-069 governs API generation. Verification: 17 focused dice, check, MCP, service and API tests passed. TestClient asserted 200 results with stable IDs and 400 on invalid expressions or incompatible fields. OpenAPI refreshed. Ruff, diff check and Bandit passed for application code.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Expose persisted dice and adapter checks through REST and MCP, preserving the original result on retry.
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
