---
id: TASK-15741
title: Release late microphone grants after leaving Speech recording
status: Done
labels:
- webui
- audio
- regression
references:
- TASK-15723.103
- https://github.com/rmusser01/tldw_server/pull/3732
- apps/packages/ui/src/components/Option/Speech/SpeechPlaygroundPage.tsx
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Finish the ordinary Speech recorder portion of TASK-15723.103 from audit PR #3732. At dev 0cb8fe10f7 the real recording button under /speech (also reached from /audio) can start MediaRecorder and retain every microphone track when the browser grants permission after the user has left. STT already retires late grants in eb0c8c9e52.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 After leaving Speech while permission is pending, a late grant starts zero recorders, stops each returned track once, and leaves the capture owner released.
- [x] #2 A late grant or denial from an abandoned request cannot notify, stop or release a newer recording. Current permission denial stays visible and recording can be retried.
- [x] #3 Retain source selection, the browser microphone prompt, normal recording and transcription, and the existing STT controls. Verify the Speech and STT recording entry points against controlled microphone grants.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The WebUI entry at apps/tldw-frontend/pages/audio.tsx redirects to /speech. apps/tldw-frontend/pages/speech.tsx loads the Speech route, whose Start dictation control uses SpeechPlaygroundPage.tsx. The separate /stt route reaches RecordingStrip and useAudioRecorder. Dev commit eb0c8c9e52948d8d2887eeefc76d46bd879dc283 already protects that hook. Its real RecordingStrip passed the A-unmount, new capture, late-A-grant sequence with one stop per old track and no interruption to the new recording.

At 0cb8fe10f705ab2b14e46925783c4fdc49b53a51 four of the five new Speech cases failed. A late grant started one recorder and stopped neither of two tracks. The same tracks stayed live after a newer recorder started. A late denial posted one global error on the newer screen. Switching to Listen while waiting retained the microphone owner. The current-denial retry control and all five existing Speech audio-source cases passed. All 102 open PR file lists were checked. The microphone start handler at the head of #3269 matched dev byte for byte. #2630 and #3727 changed streaming TTS WebSockets. The independent Document Workspace narration audit is TASK-15723.214.

The Speech playground now retires its pending microphone request when its recording controls leave the page or become hidden. Browser grants still use the requested device and native permission prompt. Each abandoned grant stops only the tracks it received. Existing active recordings keep the ordinary Stop and transcription behavior. ADR required: no. The change follows the established audio capture coordinator, per-device preferences and browser permission contract.
Implementation and verification are available in PR https://github.com/rmusser01/tldw_server/pull/3755 against dev.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
All 201 focused Vitest cases passed across 23 files, including the five new controlled permission cases and existing Speech, STT, capture coordinator and route controls. A Chromium test exercised the real Next.js Speech page, native MediaRecorder and synthetic Web Audio tracks across navigation and mode changes. Each abandoned grant ended both tracks exactly once, only the newer recordings started, and Stop released each newer track and capture claim. The test used synthetic permission callbacks and a stubbed API. Scoped TypeScript, canonical shared-UI ESLint and git diff --check passed. The scoped Bandit directory scan found zero Python files.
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
