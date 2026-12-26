---
id: TASK-17906
title: Match model-type name hints at name boundaries
status: Done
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
- [x] #1 Names such as inkling-2-mini, influx-chat, invoice-parser and speechless-llama2 are typed as chat by server and UI
- [x] #2 Real media models such as kling-v2, kwaivgi/kling-1.6, veo-3, gpt-4o-mini-tts, cosyvoice-v2 and xtts-v2 keep their media type in both
- [x] #3 Focused backend and UI tests, Ruff, mypy ratchet and Bandit pass
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. The existing name heuristic is corrected; no contract, schema or dependency changes.

Ambiguous hints (flux, recraft, veo, sora, kling, whisper, asr, tts, ttsd, speech, audio, voice, voicechat) must not touch another letter; a digit or v<digit> may follow. Other hints stay substrings so compounds such as cogvideox still match. Compounds the rule no longer reaches (cosyvoice, xtts, neutts, ...) are listed. 'embedded' no longer counts as 'embed'; the pricing-catalog filter uses the same check. The server and UI lists are copies and carry comments and paired tests to keep them in step.

Verification on the final code: 224 backend tests, 369 UI tests, Ruff and mypy ratchets 0 new findings, Bandit clean. The new cases failed on dev first (17 backend, 16 UI). Two Opus reviews; findings fixed.

Known limits: image and video stay substrings, so a name like pilgrimage-7b is still typed as image. Unlisted unhyphenated media names (for example fluxpro, whisperlive) are now typed as chat. Not checked live in a browser.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Chat models such as inkling-2-mini are no longer typed as video because their name contains kling. The server and the chat page now match ambiguous media hints as whole name parts, and real media models keep their type.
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
