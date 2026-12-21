---
id: TASK-16431
title: Fix Persona Guide narration ownership and contextual pointing after PR 5035
status: Done
labels:
- webui
- tutorials
references:
- https://github.com/rmusser01/tldw_server/pull/5069
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Keep opt-in narration scoped to its tour and browser speech owner. Offer matching controls to the guide and retire pointers that no longer match.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Account changes and tab hiding stop narration even between steps.
- [x] #2 Unrelated speech hook cleanup leaves playback intact and foreground speech still takes priority.
- [x] #3 Chat questions use real available controls without walkthrough fallbacks.
- [x] #4 Reused nodes lose stale guide pointers.
- [x] #5 Regression tests and focused UI checks pass.
- [x] #6 A late foreground voice lookup cannot displace a newer browser request.
- [x] #7 Read Along and hook playback transfer native speech ownership without stale cleanup.
- [x] #8 The Start Fresh prompt accurately describes both Chat layouts.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Follow-up to #5035. Plan in IMPLEMENTATION_PLAN_persona_guide_5035_followup.md. No new ADR required. Existing Chat, speech and Buddy boundaries from ADR-009, ADR-046 and ADR-137 are unchanged.
Reproduced all four review findings on dev with seven failing cases. Two further tests exposed foreground handoff and clip-to-browser cleanup failures. Added nine cases across the launcher, real Joyride and useTTS suites. Updated both copies of the Tutorial System Developer Guide. The temporary three-stage implementation plan was completed and removed.
Verified 402 passing tests across 28 Vitest files, focused TypeScript, ESLint, docs parity, unique task IDs and git diff --check. Bandit found no Python in scope and reported zero findings. Tests use jsdom and simulated provider boundaries. No live provider or browser session was run for this follow-up.
Reopened for PR #5069 local review. Plan in IMPLEMENTATION_PLAN_persona_guide_5069_review.md. Reproduce all three findings, coordinate speech takeover and localized targeting, then verify the patch. No new ADR required. ADR-009, ADR-046 and ADR-137 still apply to these existing UI boundaries.
PR #5069 review fixes. Reproduced the late cross-hook voice lookup, native handoff in both directions, delayed Read Along setup, stale callbacks, error cleanup and inaccurate prompt for each Chat layout. Added six speech tests and extended both Start Fresh tests to check model input. Completed and removed the temporary review plan. Requester waived the human-written change summary for this PR.
Verified with locked Bun dependencies. All 566 targeted tests in 34 files passed, along with focused TypeScript, ESLint, docs parity, git diff --check, task ID and format checks. Bandit reported zero Python lines and zero findings. Full shared UI run stopped at the existing source-grounded Chat failure. Separate reruns on e7397d6baf and the patch reproduced the same five failures in saved Chat (source metadata and multi-attachment rejection) and Collections (auth, setup and connected tabs). The earlier shared install lacked the jsdom patch and UI dependencies. jsdom, Prompt Assist and VisualPackEditor passed with the locked install. Browser speech and model calls were simulated.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Narration consent now follows the active tour. Browser speech requests preserve foreground order across voice and provider lookups, and Read Along releases the native queue on handoff or failure. Contextual answers use available controls and localized New Chat instructions that work in both layouts. Stale pointers retire when elements cease to match.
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
