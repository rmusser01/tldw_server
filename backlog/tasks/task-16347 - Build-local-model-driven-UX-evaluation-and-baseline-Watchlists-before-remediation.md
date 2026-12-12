---
id: TASK-16347
title: Build local model-driven UX evaluation and baseline Watchlists before remediation
status: Done
labels:
- ux
- watchlists
- evaluation
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Section 21 hybrid plan, reusable browser harness and 32 goals by three personas on 2a0de368ee.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Reusable isolated browser evaluation with trace, independent grading and tests
- [x] #2 Record all 96 pre-change session outcomes including limitations
- [x] #3 Update section 21 and verify artifacts
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Standalone local test harness only, no production persistence, authority, API or scheduler changes. ADR-015 concerns API evaluators. ADR-109 and ADR-116 are proposed Watchlists context.
Design and staged plan Docs/Design/UX_EVALUATION_BASELINE_2026_12_11.md. Frozen WebUI via git archive 2a0de368ee. Isolated local classifier, no remote credentials.
Section 21 now has a local model phase followed by the human protocol. Runner, pack, auditor and tests in tools/ux_eval. Pilot found and resolved Playwright socket handling, explicit JPEG export, app chrome, telemetry and latest-briefing mock issues. 18 focused tests passed. Baseline in progress using frozen protocol e0bc7ccd and 2a0de368ee.
Frozen WebUI 2a0de368ee. Section 21 and Docs/Reviews/WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11/Baseline/README.md link the 96-session evidence. Replayed all 96 ledgers, validated 96 JPEGs and starting populations, compared published to original, checked links and runner hashes. Focused suite 19 passed, Ruff format/check clean, Bandit clean on runtime tools. No product changes. The model always predicted done. Only 18 had deterministic submission checks. Other goals exploratory. No real delivery, participant testing, screen-reader testing or human timing.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Built reusable offline MLX and Playwright evaluation, independent synthetic request checks, trace auditor and paired reporting. 32 goals × three persona prompts on pre-remediation source. Three isolated audio retries verified. Three regenerations omitted IDs, two large reports requested only 200 of 500 IDs, ten attempts had no decisive submission and 78 were exploratory. Preserve human validation as phase two.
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
