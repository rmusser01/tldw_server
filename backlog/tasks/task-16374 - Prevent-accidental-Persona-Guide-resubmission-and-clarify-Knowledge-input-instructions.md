---
id: TASK-16374
title: Prevent accidental Persona Guide resubmission and clarify Knowledge input instructions
status: Done
labels:
- webui
- tutorials
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Live Chrome reuses Cancel as Submit during a click. Qwen also described the Knowledge text field as a button.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Cancel stops the active question without resubmitting or losing the draft and explicit retry works.
- [x] #2 Knowledge help identifies the text field with no private input in guide requests.
- [x] #3 Verify with regression tests and local Qwen in Chrome.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan under Docs/Design/2026-12-12-persona-guide-assistance.md. Reproduce on the private guide, test the click and Knowledge prompt, then verify against local Qwen and Kokoro. No ADR required. This preserves the existing guide, authored context and provider contracts.
Before the fix Chrome sent two POSTs. The original click submitted the same button after it changed from Cancel to Ask. jsdom lacked that timing, so the regression test checks canceled activation, signal, retained draft and explicit retry. Both new cases failed before the patch. All 108 tests across eight tutorial and avatar suites passed afterward. Focused tsc, ESLint, locale consistency and diff checks passed. Bandit scanned the touched directories with no Python lines.
Chrome with local llama.cpp Qwen3.8-27B returned the text field instruction and spotlighted the exact Knowledge input. Cancel yielded one aborted POST, retained the editable draft and no guide. An explicit retry returned HTTP 200 with the correct target. Local Kokoro af_heart checks include advancing during speech, stopping, skipping, and preserving silence after stop. No remote services exercised. English tutorial copy updated in both locale forms and fallback. Private profile refreshed from the four changed runtime files.
PR #5035 against dev at https://github.com/rmusser01/tldw_server/pull/5035 covers TASK-16371, TASK-16372, TASK-16373 and TASK-16374. Integration preserved dev’s avatar video callbacks. All 260 tests in 17 suites, focused TypeScript and ESLint passed. No new ADR required. ADR-009, ADR-046 and ADR-137 retain the existing Chat, Persona Live and Buddy boundaries.
Renumbered the Persona Guide tasks for #5035 to avoid collisions with #4943, #4948, #4466 and #3491. No Python code changed. Bandit has no applicable files. The full all-pages smoke suite, extension parity and hosted models remain unverified.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Cancel now prevents browser activation after the button changes back to Submit. Knowledge tutorial text identifies the field so the model can advise typing without reading the user draft.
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
