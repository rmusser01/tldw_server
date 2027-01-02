---
id: TASK-17907
title: Type chat models whose names merely contain image or video correctly
status: To Do
labels:
- bug
- llm
- webui
dependencies:
- TASK-17906
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Known limit left by TASK-17906 (PR #6029). The image and video name hints still match anywhere in a name, so a chat model such as pilgrimage-7b is typed as image and hidden from the chat page. They were left as substrings because real compounds such as qwenimage, imagen, hunyuanvideo and cogvideox need them. The lists live in llm_providers.py and TldwModels.ts and must stay in step.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Names such as pilgrimage-7b are typed as chat by server and UI
- [ ] #2 imagen, qwenimage, gpt-image-1, hunyuanvideo and cogvideox keep their media type in both
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [ ] #1 Acceptance criteria completed
- [ ] #2 Tests or verification recorded
- [ ] #3 Documentation updated when relevant
- [ ] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [ ] #6 Known skips or blockers documented
<!-- DOD:END -->
