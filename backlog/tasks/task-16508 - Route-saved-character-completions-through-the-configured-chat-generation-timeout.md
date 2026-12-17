---
id: TASK-16508
title: Route saved character completions through the configured chat generation timeout
status: Done
labels:
- rpg
- webui
- chat
dependencies:
- TASK-16505
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The linked GM posted to /api/v1/chats/{id}/complete-v2 and hit the ordinary 10-second limit even though the WebUI stores a separate chat generation deadline. Honor the existing chat timeout for this exact endpoint. Keep explicit overrides, general defaults, session reads, writes and genuine timeout recovery unchanged.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Cover character generation and nearby non-generation routes including configured and default cases.
- [x] #2 Verify one original completion in a fresh two-account Chrome replay with untouched browser settings.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan Docs/superpowers/plans/2026-12-16-rpg-gm-inference.md. The first replay took 13.869 s just to process an uncached 783-token prompt, without hidden reasoning. Three regressions reproduced the general 10000 ms instead of the custom 75000 ms. ADR required: no. Reuse the existing chat generation policy from TASK-12101 and TASK-13260.91.
Three regression cases reproduced 10000 instead of the configured 75000 ms. All 20 timeout tests passed, with 273 frontend tests passing total. Scoped ESLint, TypeScript and diff checks passed. Bandit is Python-only. The final GM turn and the additional private turn both saved on the original request. The existing 10 s ordinary and 120 s chat presets were unchanged. Evidence and plan results in Docs/superpowers/evidence/TASK-16506/README.md.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The exact saved completion route uses the chat generation deadline and respects caller overrides. Other RPG requests keep the ordinary deadline. Neither browser generation was aborted or retried.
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
