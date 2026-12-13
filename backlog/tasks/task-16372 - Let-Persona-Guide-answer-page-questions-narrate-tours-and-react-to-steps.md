---
id: TASK-16372
title: Let Persona Guide answer page questions, narrate tours and react to steps
status: Done
labels:
- webui
- persona
- tutorials
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Extend TASK-16371 with explicit model-directed contextual pointing, opt-in tutorial speech and expressive feedback. Keep model choices limited to registered visible targets.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Ask the selected chat model about the current page and point only at an offered visible control, without actions or progress writes.
- [x] #2 Narration is opt-in, cancellable and owned by the current step.
- [x] #3 Hosts and fallback show reactions, honour reduced motion and retain existing dock state.
- [x] #4 Cover validation, isolation, speech, gestures and integration with tests and docs.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. UI-only use of existing authenticated chat and playback. ADR-009 keeps Quick Chat modes separate and ADR-046 governs Live. Design: Docs/Design/2026-12-12-persona-guide-assistance.md
Plan: IMPLEMENTATION_PLAN_guide_16351.md. Use Page Help, bounded transient pointers, opt-in TTS and local gesture/step reactions.
Completed the three planned stages and retired the temporary plan. Updated the Buddy user guide and Tutorial System developer guide. Authored UI context only, opt-in speech, step reactions and local pats. ChatCompletionRequest validated with saving disabled and tool choice none.
Verification passed. 41 focused Vitest tests in the checkout and 474 tests across 42 files in a HEAD snapshot with this UI delta, isolating unrelated Prompts edits. Focused TypeScript, ESLint, diff checks and Chromium at 1100 and 360 px passed. Browser tests used local model and speech fixtures, no live provider call. Bandit ran on the UI scope with zero Python lines and no findings.
PR #5035 against dev at https://github.com/rmusser01/tldw_server/pull/5035 covers TASK-16371, TASK-16372, TASK-16373 and TASK-16374. Integration preserved dev’s avatar video callbacks. All 260 tests in 17 suites, focused TypeScript and ESLint passed. No new ADR required. ADR-009, ADR-046 and ADR-137 retain the existing Chat, Persona Live and Buddy boundaries.
Renumbered the Persona Guide tasks for #5035 to avoid collisions with #4943, #4948, #4466 and #3491. No Python code changed. Bandit has no applicable files. The full all-pages smoke suite, extension parity and hosted models remain unverified.
PR #5035 independent review follow-up: Page Help uses the verified Chat account scope and a tool-free request for every provider, and passes slash-leading input as ordinary question text. Buddy Help and lost guide targets restore the correct keyboard focus. Active video packs use their reviewed raster art in tours, and narration respects existing browser playback. Verified 225 focused UI and transport tests, five Chromium extension guide smoke tests, scoped ESLint, published copy parity and strict MkDocs. ADR-009, ADR-046 and ADR-149 continue to govern the boundaries.
Final review found the browser speech queue is shared even when Guide owns its utterance. Existing foreground callers now retire Guide narration before queuing a native utterance, including Media Read Along and Persona Live. Independent re-review approved the handoff. The expanded verification passed 397 tests and reproduced the same three pre-existing Studio Pane router-context failures on the unchanged PR head. The new queue and narration checks passed. The changed-scope ESLint run reported zero errors.
The hosted WebUI typecheck caught the new speech-status call missing from the WebUI extension shim. Reproduced the same TS2339 with the exact WebUI compiler command, added the asynchronous idle result to the no-op shim, and passed WebUI and strict boundary typechecks, the two existing shim suites (18 tests), scoped lint and the shared UI lint and import-cycle gates.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The avatar opens Page Help for a contextual question, with one validated, temporary pointer or an inline answer. Authored tours can read steps aloud on request. Character reactions and idle mouse gestures respect motion preferences. No backend or persistence changes.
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
