---
id: TASK-13905
title: Kokoro's device probe timeout does not bound the adapter constructor
status: Done
labels:
- tts
- bug
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
KokoroAdapter.__init__ (core/TTS/adapters/kokoro_adapter.py:222-232 on dev e06eeec68c) runs _probe_devices (a torch import and CUDA/MPS probe) in 'with concurrent.futures.ThreadPoolExecutor(max_workers=1)' and waits future.result(timeout=device_probe_timeout_sec). At the timeout the with-exit calls shutdown(wait=True), which waits for the probe anyway, so the timeout changes only the result (CPU), not the wait. Measured while planning TASK-13893: with a probe that takes 2 s and kokoro_device_probe_timeout_sec 0.1, KokoroAdapter() took 2.00 s and logged 'Device probe timed out; defaulting to CPU'. The registry constructs adapters on the event loop (adapter_registry.py _initialize_adapter and create_adapter_with_overrides), so a hung torch import or device probe blocks the server. The probe is skipped in test mode, so no test sees it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A device probe that outlasts kokoro_device_probe_timeout_sec no longer holds KokoroAdapter() past about that bound, with a test that does not depend on test-mode detection
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
2026-12-14 PR reconciliation: No open PR fixes the Kokoro constructor timeout. #4921 touches streaming only. Stage 1 is independent. Plan: Docs/superpowers/plans/2026-12-14-tts-runtime-reliability.md. ADR check: ADR required: no. ADR path: Docs/ADR/011-audio-api-semantics.md. Existing Audio API and in-process ownership contracts stay unchanged. Planning only; offline baseline: 77 passed. Bandit not applicable to documentation.
Stage 1 started. ADR check: ADR required: no for the bounded probe; ADR-319 applies to shared engines only. Baseline 50 Kokoro tests passed.
Implemented bounded Kokoro device probing. Confirmed original 50 ms constructor probe still blocked after 1 s; repeated timeouts now share one pending worker and recover after release. Invalid timeouts default to 2 s. Native workers can still delay interpreter shutdown. Offline Kokoro adapter and cancellation suites: 103 passed, 10 warnings. Ruff clean. Project Bandit clean on runtime and both files with B101 excluded for test assertions.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Bound the constructor probe wait, preserve CPU fallback, and avoid accumulating probes on retries. Verified offline with gated regression tests.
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
