---
id: TASK-16373
title: Verify the Persona Guide with live llama.cpp and Kokoro and correct provider
  compatibility
status: Done
labels:
- persona
- webui
- tutorials
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The real llama.cpp adapter rejects tool_choice even when set to none. Verify structured replies and tour playback with real local inference.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Issue a tool-free supported request and validate model-chosen targets.
- [x] #2 Verify real pointing and playback through WebUI with local providers.
- [x] #3 Cover the compatibility regression and document the tested setup.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Follow-up to Docs/Design/2026-12-12-persona-guide-assistance.md. ADR required: no. Existing ADR-009 and ADR-046 boundaries remain unchanged. Plan: reproduce blocked tool_choice, cover supported tool-free options, test guide and speech with real local providers.
Reproduced HTTP 400 from Ask guide and saw the regression test fail before changing the request. Without tool_choice the small model returned prose or JSON missing required fields. Generic json_schema negotiated down to json_object in the current gateway. Used llama.cpp grammar with quoted localized titles and retained client validation. Other providers unchanged.
Live Chrome on Home, isolated Next.js and Python 3.12 FastAPI with real local providers. Qwen3.8-27B Q8_0 on llama.cpp with reasoning off matched Knowledge, Analysis and Chat spotlight geometry. Billing yielded no pointer but suggested unverified destinations. Four Chat responses took 3.4 to 4.4 seconds. Qwen2.5 0.5B matched two of three, misdirecting Chat. Wait for Home quick actions before asking. Kokoro ONNX af_heart via model selection with no explicit gateway backend returned two 24 kHz WAVs (6.49 and 6.34 seconds). Chrome reported play and ended. Stopping kept the next step silent and finishing stored progress.
43 tests passed in the four guide and avatar files. Focused tsc, ESLint and diff checks passed. Bandit scanned Common with no Python lines. No remote provider tested.
PR #5035 against dev at https://github.com/rmusser01/tldw_server/pull/5035 covers TASK-16371, TASK-16372, TASK-16373 and TASK-16374. Integration preserved dev’s avatar video callbacks. All 260 tests in 17 suites, focused TypeScript and ESLint passed. No new ADR required. ADR-009, ADR-046 and ADR-137 retain the existing Chat, Persona Live and Buddy boundaries.
Renumbered the Persona Guide tasks for #5035 to avoid collisions with #4943, #4948, #4466 and #3491. No Python code changed. Bandit has no applicable files. The full all-pages smoke suite, extension parity and hosted models remain unverified.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Fixed live llama.cpp guide requests by omitting the blocked tool setting and constraining output to available control labels. Documented local speech setup and covered the request and duplicate-title handling. Model accuracy remains provider dependent.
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
