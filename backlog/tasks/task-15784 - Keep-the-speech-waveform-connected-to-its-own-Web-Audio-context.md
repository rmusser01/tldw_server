---
id: TASK-15784
title: Keep the speech waveform connected to its own Web Audio context
status: Done
labels:
- webui
- audio
- playback
references:
- https://github.com/rmusser01/tldw_server/pull/3793
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Both /tts and /speech return valid short-form audio but hit the route error boundary when the waveform mounts under the shipping Next StrictMode configuration. Cleanup closes the context while retaining its MediaElementAudioSourceNode. Chromium rejects connecting that source to an analyser in the newly created context.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 An active waveform survives StrictMode effect replay, pause and restart on one media element. Real unmount releases graph and animation resources.
- [x] #2 Both canvas-enabled Next entries play and decode a locally generated buffered result, recover normally after navigation and restart, and retire a pending synthesis when leaving.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
A real Chromium run reproduced the error on both entries on 99bb66c1ae. The separate object URL ownership finding was previously fixed by f31df6bac0. None of 141 open PRs touches WaveformCanvas.tsx. Verify the native failure, add a focused mounted regression, then verify playback, recording-stream cleanup, browser speech and previews.
On baseline 99bb66c1ae, a mounted StrictMode playback test and real Chromium at both routes reproduced the cross-context InvalidAccessError. The recording-stream ownership control passed on the baseline. On the fix, 104 tests in 11 suites passed, including the mounted graph lifecycle, buffered and streaming playback, browser speech and voice previews. Scoped TypeScript and ESLint passed. Bandit counted zero applicable Python lines in the two TSX files.
Both canvas-enabled Next routes passed in Chromium with synthetic API replies supplying a 0.128-second PCM WAV. The real media element played to completion, navigation closed the context and released the URL, returning played a second result, and leaving during a third request aborted the fetch. Both routes finished with two closed contexts, two revoked URLs, zero live URLs and zero page errors. The independent buffered-audio ownership change landed in f31df6bac0.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Keep each media element source and its AudioContext together during StrictMode effect replay. Immediately disconnect the graph and cancel its animation when playback stops. A genuine unmount closes the context after synchronous replay has had a chance to reattach. Added regression coverage for media-element playback and caller-owned recording streams.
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
