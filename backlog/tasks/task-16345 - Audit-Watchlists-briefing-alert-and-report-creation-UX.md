---
id: TASK-16345
title: Audit Watchlists briefing, alert and report creation UX
status: Done
labels:
- watchlists
- ux
- docs
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Independent WebUI review with scenario, implementation, comparative and browser evidence. Documentation only.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Map all 32 scenarios and distinguish measured, inspected and simulated evidence
- [x] #2 Deliver dated review, browser evidence, annotated alternatives, priorities and validation plan
- [x] #3 Verify references and scope, run Bandit and commit only review artifacts and tracking
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Review only, no durable rule changes. Docs/ADR/109-watchlists-partial-runs.md and Docs/ADR/116-watchlists-feed-auto-pause.md are proposed context. Plan: 1 inventory and define measurements, 2 exercise synthetic workflows, 3 evaluate and design, 4 verify and commit.
Plan: IMPLEMENTATION_PLAN_watchlists_review_16345.md (temporary); final review at Docs/Reviews/WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11.md. Source snapshot 23327eb1b5. ADR-003 applies to future worker decisions.
Inventory complete. Chromium 145, synthetic routes. Traced all three keyboard submissions. Same 500-item run sent 200 IDs via drawer and 500 via Updates. Code trace shows monitor delivery inherited on manual creation. No live messages or model calls.
Verified 24 sections, 32 scenario IDs (6 directly tested, 15 inspected, 3 simulated, 8 unsupported), 21 finding IDs, 16 annotated B frames plus A/C sketches, two Mermaid diagrams, local link targets, table shape, weighted scores and 32 readable PNGs. Keyboard paths and all 5 starting sizes plus 2 CSS reflow simulations exercised with synthetic APIs. No live notifications, worker, speech, native zoom or screen-reader claims. Bandit directory scan found no Python in documentation scope. Temporary plan retired after verification.
Backlog normalization and staged whitespace checks passed. Scope is 35 documentation, evidence and tracking files. No production tests run for this documentation-only change.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Documented scope and audience risks, reduced-motion popup failure and proposed staged remedies in Docs/Reviews/WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11.md and adjacent artifacts. No production changes.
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
