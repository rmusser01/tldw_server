---
id: TASK-16371
title: Guide existing WebUI tutorials with the active avatar
status: Done
labels:
- webui
- persona
- tutorials
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Use one avatar to point at Joyride targets with localized step bubbles, including a temporary onboarding guide and an option for standard tours. Preserve conversation state, focus and saved placement.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Active independent and Persona avatars follow resolved tutorial steps with a standard tour option.
- [x] #2 A temporary guide works without an attachment and respects reduced motion, narrow layouts and cleanup.
- [x] #3 Cover behavior with tests, document the feature and verify in a browser.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This is local presentation of the existing Joyride flow. ADR-046 Chat and voice ownership remains unchanged. Design: Docs/Design/2026-12-12-persona-tutorial-guide.md
Plan: IMPLEMENTATION_PLAN_persona_tutorial_16350.md. Tests first for Joyride, host handoff, geometry and preference.
Implemented guide movement, localized Home dialogue, inline fallback and shared host artwork handoff. Page Help persists an opt-out. Checked Next, Finish, Replay, Skip, standard mode and reduced motion in a Chromium harness at 360, 980 and 1140 px. Shared UI typecheck reports unrelated diagnostics. Focused tsc and lint pass. In the mixed checkout the expanded test suite reports one Prompts anchor assertion from existing unstaged Prompt/index.tsx changes. Verifying against HEAD plus only the scoped files.
Verified identical guide files on a clean HEAD snapshot: all 440 tests passed across 37 suites including the Prompts contract. ESLint, focused TypeScript, locale parity and diff check passed. Bandit had no Python to scan. Browser smoke also passed with a fixture-backed attached avatar. All three stages of IMPLEMENTATION_PLAN_persona_tutorial_16350.md complete, temporary plan removed per AGENTS.md.
PR #5035 against dev at https://github.com/rmusser01/tldw_server/pull/5035 covers TASK-16371, TASK-16372, TASK-16373 and TASK-16374. Integration preserved dev’s avatar video callbacks. All 260 tests in 17 suites, focused TypeScript and ESLint passed. No new ADR required. ADR-009, ADR-046 and ADR-137 retain the existing Chat, Persona Live and Buddy boundaries.
Renumbered the Persona Guide tasks for #5035 to avoid collisions with #4943, #4948, #4466 and #3491. No Python code changed. Bandit has no applicable files. The full all-pages smoke suite, extension parity and hosted models remain unverified.
The extended UI run passed 477 of 479 tests. Both stale tutorial selector expectations reproduced on unchanged dev 4d1bce92fd. Updated the Watchlists sequence for Reports and verified current Prompts targets and both faceted filter controls. All 13 selector contract tests passed on rerun. No runtime code changed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Existing Joyride tours now display the active avatar or a temporary Pixel Migu guide. Home includes authored dialogue. Page Help offers a persisted standard-mode opt-out. Motion and presentation are local, with no change to chat, voice, or saved position. See Docs/Design/2026-12-12-persona-tutorial-guide.md.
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
