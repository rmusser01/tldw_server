---
id: TASK-16525
title: RPG 10 P2 - Custom rules systems
status: Done
labels:
- rpg
- P2
dependencies:
- TASK-16469
references:
- Docs/superpowers/plans/2026-12-15-rpg-gameplay.md
- Docs/Design/RPG-gameplay.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Allow additional systems and homebrew mechanics alongside the bundled adapters.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Define validated system metadata, actor fields, dice and check rules without executing arbitrary code.
- [x] #2 Select a version for a campaign and preserve existing sessions when definitions evolve.
- [x] #3 Test an original system, invalid definitions and compatibility with all bundled systems.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
RPG gameplay roadmap step 10 of 12. Dependencies track the requested delivery order.
ADR assessment: Use ADR-345 to pin a validated rules definition at session creation. No code execution or plugin loader. ADR-069 and ADR-325 govern the API and UI. Plan: Docs/superpowers/plans/2026-12-15-rpg-gameplay.md. Design: Docs/Design/RPG-gameplay.md.
ADR required: no. Uses the existing per-owner event log, ADR-345 replay boundary, ADR-069 API types and ADR-325 frontend checks. Verification: 35 custom and bundled sheet cases, 29 context and custom cases, an HTTP lifecycle test and 77 UI tests passed. 21 scoped TS files clean. Bandit, ESLint and Ruff passed. OpenAPI regenerated.
Review follow-up with TASK-16522. Support targets through 2100 for the largest custom dice pool with a modifier. The built-in d20 adapters still cap targets at 100. Added request, custom sheet and GM parsing tests. The frontend cases passed and the full RPG backend run includes the 20d100 regression.
Previously TASK-16470 on the local RPG branch. Renumbered during integration to avoid an open PR collision.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Campaigns can select immutable declarative rules with a dice pool, comparison and attributes. Sessions and continuations keep their version. Bundled and custom sheets remain separate.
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
