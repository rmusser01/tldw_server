---
id: TASK-16537
title: Restore Persona Guide Home targets and llama.cpp structured answers
status: Done
labels:
- webui
- bug
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Follow up #5069 after live dev testing. Restore Getting Started on WebUI Home and diagnose slow Kokoro narration.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Resolve the three real Home links and run the tour even when optional links are hidden
- [x] #2 Keep llama.cpp guide JSON out of reasoning and cover other providers
- [x] #3 Record narration latency evidence and verification in the PR
- [x] #4 Stabilize Quick Chat startup, verify the real hosted Home route, and match launcher counts to visible tour steps
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. ADR-137 (Docs/ADR/137-webui-home-control-center-and-multi-persona-hub.md) governs distinct Home surfaces. This restores links and uses existing llama.cpp request options. ADR-011 audio routing is unchanged. Plan: reproduce with the rendered dashboard and guide request tests, fix and verify both paths, measure Kokoro separately and publish results.
Regression checks reproduced missing llama.cpp template options and missing Home links before the fixes. The hosted case also failed before applying the existing route allowlist. The seven targeted UI suites passed 108 tests. A standalone test using the patched guide and rendered Workspace Hub sent synthetic questions directly to local llama.cpp Qwen. It selected /knowledge in 18.6s and /media-multi in 5.1s. This did not rerun the complete Chrome / FastAPI setup.

Narration investigation: the prior browser trace received two WAV segments in 69.77s and 32.62s. The player prefetches the next segment during playback (useTTS.tsx), leaving about 25.5s of silence after the first 7.10s clip. _project_tts_provider_overrides sets credentials_resolved, so _get_adapter uses create_adapter_with_overrides and closes a request-owned instance. In a separate local CPU probe with Kokoro ONNX af_heart, first load took 22.66s, with synthesis taking 14.05s and 10.59s for the two segments. Reloads took 2.97–3.45s. The same short segment synthesized in 7.03s on a fresh instance. Both runs exceeded its 1.94s audio duration. Combined text took 25.10s to synthesize, delaying first sound. High load limits comparisons. Profile initialization, inference and response finalization under steady load before considering scoped reuse. Do not share credentials across requests. No TTS behavior or caching changes.
Draft follow-up PR https://github.com/rmusser01/tldw_server/pull/5854 against dev. Final local verification: 108 tests in 7 suites passed, ESLint zero warnings, no scoped TypeScript diagnostics and git diff --check clean. Updated Docs/Code_Documentation/Tutorial_System_Developer_Guide.md. Bandit was run from the project virtual environment but cannot parse TS/TSX. No Python changed.
PR #5854 originally shared TASK-16534 with the unrelated logout test in #5853. Renumbering only the Persona Guide task preserves the earlier logout ID and all verified implementation files.
Reopened for local review of PR #5854. Reproduced the startup timing failure, the hosted Home listing and both launcher count mismatches. The wider suite also found a stale two-argument expectation for a normal Quick Chat start without a guide point.
PR #5854 review fixes. Hosted Home renders the trial landing page, so the dashboard tutorial is omitted there. The real route test covers this and preserves Chat tutorials. Quick Chat and Page Help use the same optional target filter as Joyride. Launcher tests wait for visible content and exercise one and three steps. Updated the direct start assertion for the optional point argument. All 201 tests in 16 suites passed, including both real Joyride and Quick Chat. Twelve focused cases also passed with default timeouts. ESLint, scoped TypeScript diagnostics on 12 files and whitespace checks passed. Bandit could not parse the 12 TS/TSX files. No Python changed. ADR-137 still governs the Home surfaces, with no new architecture decision.
Review follow-up: synced Docs/Published/Code_Documentation/Tutorial_System_Developer_Guide.md mirror to match Docs/Code_Documentation; restored HTMLElement.prototype.getBoundingClientRect spy in try/finally in CompanionHomePage.test.tsx; added getting-started to p1-target-contracts.test.ts.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Restored self-hosted Home guide targets, aligned launcher counts with visible steps, and excluded the dashboard tour from hosted Home. Stabilized Quick Chat integration coverage. Disabled thinking only for llama.cpp guide completions and documented measured Kokoro costs without changing TTS runtime behavior.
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
