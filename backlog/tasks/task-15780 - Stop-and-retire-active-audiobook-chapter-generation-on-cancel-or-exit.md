---
id: TASK-15780
title: Stop and retire active audiobook chapter generation on cancel or exit
status: Done
labels:
- webui
- audiobooks
- tts
references:
- TASK-15723.116
- apps/packages/ui/src/hooks/useAudiobookGeneration.tsx
- apps/packages/ui/src/components/Option/AudiobookStudio/__tests__/AudiobookGeneration.cancellation.test.tsx
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-15723.116 partially survives on dev. Bulk Cancel aborts an established provider signal, but the real Generate panel leaves the current chapter generating, unmount does not abort, and late work can overwrite another run.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Cancel and unmount abort provider setup, active synthesis and pending metadata work where supported. The canceled chapter can restart immediately and later chapters stay idle.
- [x] #2 A stale result, rejection or cleanup cannot publish audio, report failure/completion, revoke previous playable audio or alter another run. Normal single and bulk generation preserve duration and gateway provenance.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Two real GenerationPanel/Zustand probes failed on dev 99bb66c1ae. The configured synthesis request already accepts AbortSignal. Reuse that API. ADR-011 governs speech routing; no new durable architectural decision.
Compared origin/dev 99bb66c1ae to all 133 open PR heads and the previous full file census, including published audiobook storage PR 3739. Existing c6e5a2001d passes a live AbortSignal into bulk synthesis, but previously the active chapter stayed generating after Cancel, route exit kept the signal live, late settings still dispatched synthesis, an immediate restart skipped chapter A, and cancellation during metadata loading published the abandoned audio. All six original mounted regressions failed on dev. The established provider adapters pass the supplied signal to tldw, OpenAI and ElevenLabs.
Use one captured controller per single or bulk generation, tear down only the hook instance that owns it, restore a canceled chapter synchronously and ignore late results, rejections, callbacks and cleanup. Audio metadata listeners detach on cancellation. Release the provisional URL on failure or cancellation, and release the previous playable URL only after successful replacement. Native Chromium verified keyboard Cancel, immediate restart, stale completion and route exit through the production GenerationPanel with deferred fixture speech.
Frozen Vitest 4.0.18/jsdom 28.1: 30/30 generation, provider, gateway and migration tests with the default timeout, including eight new mounted ownership regressions; 6/6 existing StudioPage tests passed with a scoped 20-second runner timeout. The dense status test, which mocks the generation hook, exceeded five seconds on unchanged dev and the candidate under system load. No repository test timeouts were changed. Scoped TypeScript and ESLint passed, git diff --check and backlog-py normalization/ID checks passed. Bandit has no Python to analyze in the touched TypeScript scope. Native Chromium verified the active provider signals, the restart order A/A, pending chapters and zero abandoned audio allocations; no remote speech service was used.
Review and native verification are published in https://github.com/rmusser01/tldw_server/pull/3788 against dev.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Cancel and leaving the generation UI now retire the active synthesis, immediately make the chapter available to retry, and keep stale jobs from publishing audio or changing a restarted queue. Single and bulk generation share the same guarded chapter path and preserve existing successful output metadata.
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
