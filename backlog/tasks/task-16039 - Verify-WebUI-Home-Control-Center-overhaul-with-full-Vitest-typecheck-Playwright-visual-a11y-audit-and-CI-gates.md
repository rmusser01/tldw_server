---
id: TASK-16039
title: Verify WebUI Home Control Center overhaul with full Vitest, typecheck, Playwright
  visual/a11y audit, and CI gates
status: Done
labels:
- webui
- ux
- verification
- qa
dependencies:
- TASK-16037
- TASK-16038
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Run comprehensive end-to-end verification across all touched modules after Phases 1-3: Vitest suites, TypeScript typecheck, ESLint on touched UI paths, Backlog task ID and format ratchet checks, Bandit on touched Python/CI paths (if any), and live Playwright visual + axe-core WCAG 2.1 AA inspection across Desktop (1440x900 Light/Dark), Tablet (1024x768), Mobile (390x844 Light/Dark), FTUE, Overload, and Degraded states.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 All touched Vitest test suites and TypeScript typecheck pass with zero errors
- [x] #2 Live Playwright re-audit verifies zero horizontal overflow, single-row mobile header, Action Center above the fold, Companions roster + Quick-Ask, and 0 axe-core WCAG 2.1 AA violations
- [x] #3 Backlog task format ratchet and task ID uniqueness checks pass; temporary plan file cleaned up or finalized
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR check: ADR required: no (verification task for Docs/ADR/096-webui-home-control-center-and-multi-persona-hub.md).
Governing ADR renumbered to Docs/ADR/137-webui-home-control-center-and-multi-persona-hub.md (TASK-16032); tasks renumbered to TASK-16032..TASK-16039 before PR against dev.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Verified all Home Control Center overhaul phases (TASK-15980..TASK-15986) post-edit: Vitest 28/28 touched test files (162/162 tests) passed; TypeScript (tsc --noEmit with 8GB heap) exited 0; ESLint passed with 0 issues on touched apps/tldw-frontend files; live Playwright + @axe-core/playwright populated audit passed across all 10 scenarios (1440x900 Light/Dark, 1024x768 Light, 390x844 Light/Dark, FTUE/Personalization-off, Degraded, Overloaded with 80-char identifier & 42 items capped at 6, and /companion?section=goals&id=goal-1 Light/Dark) with 0 WCAG 2.1 AA violations, 0px horizontal overflow, 57px single-row mobile header, verified Customize Home Reset, single-slot Floating Buddy swap, and Quick-Ask /chat handoff. Fixed mobile refresh aria-label, /companion document title, light-mode tinted badge contrast, and mobile ActionCenter title wrapping surfaced during live audit. Removed temporary IMPLEMENTATION_PLAN_home_control_center.md; stopped temporary Next.js dev server cleanly. Bandit not applicable (no Python source files modified). Backlog format ratchet verified.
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
