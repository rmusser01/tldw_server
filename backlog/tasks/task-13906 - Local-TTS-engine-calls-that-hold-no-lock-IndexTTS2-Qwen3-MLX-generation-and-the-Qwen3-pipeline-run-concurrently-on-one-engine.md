---
id: TASK-13906
title: 'Local TTS engine calls that hold no lock: IndexTTS2, Qwen3 MLX generation
  and the Qwen3 pipeline run concurrently on one engine'
status: In Progress
labels:
- tts
- bug
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Thread-offloaded engine calls with no lock, on dev e06eeec68c: index_tts_adapter.py:290 (generate), :427 and :437 (stream); qwen3_runtime_mlx.py:195 (generation); qwen3_tts_adapter.py:740 (_invoke_backend) and :1020 (the stream worker, which keeps running after its consumer is cancelled). Two requests run them concurrently on one engine, and a cancelled request's call keeps running beside the next one. Recorded as out of scope in the TASK-13856 plan (Docs/superpowers/plans/2026-10-18-tts-cancellation-registry.md, Review Focus 4) and never filed; TASK-13893 changed only model loads.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each listed call is held through hold_tts_engine on a per-engine lock, or the engine is documented safe for concurrent calls with the reason
- [ ] #2 Each locked site has a test for a plain task cancel and an anyio cancel scope
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
2026-12-14 PR reconciliation: #4921 and #4980 touch streaming or validation. #5326 improves Qwen3 cleanup but uses a per-stream lock, not shared engine ownership. Stages 2–3 cover IndexTTS2 and Qwen3; coordinate with #5326 before editing the producer. Plan: Docs/superpowers/plans/2026-12-14-tts-runtime-reliability.md. ADR check: ADR required: no. ADR path: Docs/ADR/011-audio-api-semantics.md. Existing Audio API and in-process ownership contracts stay unchanged. Planning only; offline baseline: 77 passed. Bandit not applicable to documentation.
Revised design supersedes initial assessment. ADR check: ADR required: yes. ADR path: Docs/ADR/344-local-tts-engine-retirement.md (Proposed). Shared engine retirement and ordered lifecycle ownership outlive request cancellation. See revised plan: Docs/superpowers/plans/2026-12-14-tts-runtime-reliability.md.
Stage 2 started. Baseline: 113 passed. Rechecked #4921 and #4980; both open at the planned heads. Preserve encoding and input semantics; Qwen3 remains for Stage 3.
Stage 2 complete: per-loop engine identity lock for IndexTTS2 buffered calls and lazy stream pulls through worker close. All eight cancellation combinations reproduced overlap before the fix. Reviewed eviction pinning, independent engines, late failures, reference cleanup and both cancellation modes during close. Offline IndexTTS2 adapter, eviction and shared cancellation suites: 126 passed, 21 warnings (seed 13906). Ruff and diff checks passed; project Bandit clean on runtime and tests (B101 excluded for tests). Reconcile #4921 writer loop and #4980 inputs if merged. Stage 3 Qwen3 pending; recheck #5326.
Stage 3 independent work complete. MLX and buffered Qwen3 serialize by live backend. Retain references and dispose late coroutines, reject stale waiters, retire shared pipelines once after draining workers. Verified cancellation, aliases, fallback modules and one/two-slot real cache eviction. Offline suites: 161 passed, 30 warnings (seed 5326); Ruff, Bandit (B101 excluded on tests), diff check clean. #5326 closed unmerged and moved to open draft https://github.com/rmusser01/tldw_server/pull/5375 (cc11e75935). Native stream ownership including mixed buffered contention and eviction deferred by request. Keep In Progress.
Stage 5 registry review reproduced a missed Qwen3 retirement after a key was reused. Retire by recorded pipeline identity, not the current slot. Regression verifies generation drains before close and the replacement survives. Five-stage offline suites plus registration: 394 passed; shuffled cancellation repeat: 150 passed, no runtime, unraisable or resource warnings. Runtime Ruff and Bandit clean. #5375 still open; native streaming remains deferred.
Rebased #5386 on c56e1e7fdd7. Renumbered the proposed engine retirement decision to ADR-344 to avoid the Workspace decision on #3020. All 387 offline checks and 154 reordered cancellation checks passed. No new Ruff, mypy or Bandit findings. The adapter and Qwen3 tests still conflict with #5375. Keep this task open pending mixed streaming and buffered ownership verification.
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
