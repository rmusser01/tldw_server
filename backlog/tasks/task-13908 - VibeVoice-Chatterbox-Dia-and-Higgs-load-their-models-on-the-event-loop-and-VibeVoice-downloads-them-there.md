---
id: TASK-13908
title: VibeVoice, Chatterbox, Dia and Higgs load their models on the event loop (and
  VibeVoice downloads them there)
status: Done
labels:
- tts
- bug
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Four local adapters load model weights synchronously on the event loop, so each load stalls every request on the server, including the in-process TTS jobs worker's lease renewal. On dev e06eeec68c: VibeVoice initialize() runs from_pretrained (core/TTS/adapters/vibevoice_adapter.py:416-470) after _download_models (:576), whose huggingface_hub.snapshot_download (:610) is a multi-GB download on the loop, and _reload_model_for_variant (:1341-1359) re-runs initialize() under _model_state_lock; Chatterbox loads lazily from generate() (chatterbox_adapter.py:492, :1055) through _get_model/_get_vc_model -> _load_chatterbox_runtime (:631-651, called at :1368, :1395, :1420, :1449), so the first request stalls every request; Dia (_load_dia_model, dia_adapter.py:257, :280) and Higgs (HiggsAudioServeEngine at higgs_adapter.py:235) have the same shape. TASK-13855/13857 fixed this class for NeuTTS (its load 'blocks the server once per process, including the in-process TTS jobs worker's lease renewal'). TASK-13893 left these four unchanged: a loop-bound load cannot be orphaned or overlap another, so they needed no load lock. Moving a load to a worker thread without the shared lock would bring back what TASK-13893 fixed, so each move must hold tts_model_load_lock (core/TTS/utils.py) through hold_tts_engine. Found by the independent review of the TASK-13893 plan.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each listed load (and VibeVoice's snapshot_download) runs off the event loop through hold_tts_engine(tts_model_load_lock(...)), keyed on the adapter's provider_key and model identity
- [ ] #2 Each moved load is a case in tests/TTS/unit/test_tts_engine_lock_cancellation.py's cross-instance matrix (test_a_new_adapter_instance_waits_for_another_instances_load_of_the_same_model), for a plain task cancel and an anyio cancel scope, with stub engines only
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
2026-12-14 PR reconciliation: #4923 changes registration, #4991 changes Dia model selection and #4981 touches reference decoding. None covers cross-instance cold starts. Recheck those patches before Stages 4–5. Plan: Docs/superpowers/plans/2026-12-14-tts-runtime-reliability.md. ADR check: ADR required: no. ADR path: Docs/ADR/011-audio-api-semantics.md. Existing Audio API and in-process ownership contracts stay unchanged. Planning only; offline baseline: 77 passed. Bandit not applicable to documentation.
Revised design supersedes initial assessment. ADR check: ADR required: yes. ADR path: Docs/ADR/319-local-tts-engine-retirement.md (Proposed). Shared engine retirement and ordered lifecycle ownership outlive request cancellation. See revised plan: Docs/superpowers/plans/2026-12-14-tts-runtime-reliability.md.
Stage 4 started. Rechecked #4923 and #4991 (registration and Dia loader changes still open), #4921 and #4981 (streaming and reference handling). Baseline: 133 offline tests passed. Work from current dev adapter contracts; retain local build results and check identity after registration.
Stage 4 complete: worker-only Dia/Higgs model construction, shared load locks through cancellation, off-loop Torch preflight, MPS tokenizer metadata, close invalidation and registration identity checks. Red: all four native sites ran on-loop, both adapters could resurrect after close or eviction, Dia retained a partial processor. Verified different-key progress, retries and late failures; corrected Higgs memory monitor test mock. 156 targeted and 250 combined offline tests passed with RuntimeWarning treated as error. Ruff and Bandit clean (test B101 excluded), diff check passed. #4923 and #4991 still open at same heads; reconcile before integration. Keep In Progress pending Stage 5 (Chatterbox and VibeVoice).
Stage 5: #4981, #4921 and #4946 still open, no loader collision. Observed 24 failing cold-load/getter cases, five cache/switch failures, two interrupted registrations and two import ownership failures before fixes. Stage 5 plus registry checks: 258 passed offline, excluding a separate Qwen3 same-name regression tracked under TASK-13906. Runtime Ruff and Bandit clean. Native calls finish under loop-local ownership; no real downloads or GPU tests.
Review of #5386 found two additional mypy argument errors in VibeVoice relative to dev 8f10ae90113. Give the built-in variant records explicit field types and read the configured device once before selecting a fallback. The 202 adapter, registration and cancellation checks passed offline. Pinned Ruff and mypy passed, as did Bandit for this adapter. No change to ADR-319. TASK-13906 remains open for native Qwen3 streaming with #5375.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Dia, Higgs, Chatterbox and VibeVoice loads now run off-loop with cancellation-safe ownership. Managed VibeVoice snapshots require validated completion; switches recover after cancellation.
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
