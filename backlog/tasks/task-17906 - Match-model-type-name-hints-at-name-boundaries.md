---
id: TASK-17906
title: Match model-type name hints at name boundaries
status: In Progress
labels:
- bug
- llm
- webui
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Chat models whose names merely contain a media hint are misclassified: inkling-2-mini contains kling and is typed as video, so tokenizer probing is skipped and the chat page offers no models. The server (llm_providers.py) and the shared UI (TldwModels.ts) each hold a copy of the substring match; the UI copy is what hides the model. Ambiguous hints must match whole name parts in both copies.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Names such as inkling-2-mini, influx-chat, invoice-parser and speechless-llama2 are typed as chat by server and UI
- [ ] #2 Real media models such as kling-v2, kwaivgi/kling-1.6, veo-3, gpt-4o-mini-tts, cosyvoice-v2 and xtts-v2 keep their media type in both
- [ ] #3 Focused backend and UI tests, Ruff, mypy ratchet and Bandit pass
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
