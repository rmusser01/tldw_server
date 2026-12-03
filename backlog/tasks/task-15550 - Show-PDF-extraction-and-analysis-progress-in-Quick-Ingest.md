---
id: TASK-15550
title: Show PDF extraction and analysis progress in Quick Ingest
status: Done
created_date: 2026-11-15 15:43
labels:
- media-ingestion
- webui
- bug
updated_date: 2026-11-15 16:09
references:
- https://github.com/rmusser01/tldw_server/pull/3477
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Bring the tested PDF progress and cancellation changes to public dev. Use the existing job status and cancellation APIs, retain self-hosted and extension behavior, and cover the worker and browser regressions. ADR assessment: no new ADR because this reuses the existing Jobs and Quick Ingest architecture; ADR-006 governs touched Python security checks.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 PDF jobs report real extraction, analysis chunks, and save stages through existing job status.
- [x] #2 Cancel reconciles the server response and prevents remaining PDF work before persistence.
- [x] #3 Public dev regression tests pass and a PR records the staging benchmark and its limitations.
- [x] #4 Required checks pass after the dev rebase and PR regression fixes.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Port against public dev 94a566393c. Reused existing Jobs and direct WebUI tracking. Preserved current worker shutdown and detached embedding credential context. Focused tests passed: 52 backend and 452 shared frontend. Corresponding staging run used a 12,695,915-byte, 44-page PDF. Browser cancellation during analysis switched to Cancelled in 0.66 s and saved no media. Median click-to-saved-result was 21.8 s without analysis and 156.9 s with DeepSeek Flash across two sequential runs per mode. One analysis repeat hit the provider output limit on five chunks. No new ADR. Existing Jobs architecture and ADR-006 apply.
Public dev PR opened. Compared Bandit scans of touched backend files against the public dev baseline. No new findings and one inherited warning. CI and human review follow the normal public PR workflow.
Rebased PR #3477 onto current dev and resolved the task ID collision with the chat-history task.
CI follow-up preserves cancellation save admission and PDF progress while keeping public call signatures and function-size ceilings. The SQLite cancellation race hook and shifted Jobs baseline were corrected. The Playground guard passes after rebasing. The audio URL test reproduces on clean dev with the CI allowlist.
Port the remaining PDF progress, lease and save/cancel barrier behavior to the landed Quick Ingest stack. Verify the per-page VLM path with red/green tests and keep queued upload cleanup. Compare the original three commits against the newer monitoring implementation.
Frontend comparison against the one-screen stack (c3332ee052): its ProcessingStep, modal/types, batch runner, orchestrator, reattachment and tests retain per-item progress, live stages, scoped receipt reconciliation and more complete late-acknowledgement handling. Replacing them would regress the newer behavior. The shared request helper exists; the DELETE status-path admission and its tests were still missing. Reproduced the rejected single-job route, added the narrow positive-ID rule and passed all 254 request-scope cases. Kept the current qualified-name scope baseline; its predecessor’s line-number edits are obsolete.
Backend port preserves the current duplicate check, detached provider credentials, and the queued upload cleanup and parser guard from #3645. Added cancellation checks for each VLM fallback page and immediately before inference. Red regression processed three pages after cancellation on page one; green processes only the first. Once a live lease admits Saving media atomically, per-job cancellation returns 409 and bulk cancellation retains independent results. An expired worker invokes the normal exact-lease recovery policy, skips SDK finalization, and preserves inputs for queued or active replacements. The expiry regression failed with a free retry; verified both exhausted and retryable cases, plus a stale lease unable to update a newer attempt.
Local validation on the #3645-aware backend: 173 focused endpoint, PDF, SDK and Jobs tests, two function and handler guardrails, and one PostgreSQL 18 test passed. Scope predicate baseline exact (28). Bandit found one inherited B608 in runtime and two unchanged B106 test fixtures (pytest B101 excluded). On the proposed one-screen UI three modal tests for rejected stop, continued polling, and late completion passed. CI acceptance remains pending on the public head.
Cumulative candidate 26d3ae6950 includes the newer modal and completed-reader staging handoff. Review exposed an exhausted PDF lease leaving its collection item processing. The regression failed against 8043e4dad2; the exact lease recovery now reports whether it transitioned, and only its verified failed row updates the collection error. Confirmed 188 endpoint, PDF, worker, Jobs, and lint-ratchet tests, including the keyed replay staging directory and active-reader sidecar. PostgreSQL 18 exact-lease retry and guarded save passed. Three stop-reconciliation modal tests passed on the actual merged UI.
[PR #3477](https://github.com/rmusser01/tldw_server/pull/3477) merged into `dev` on November 28, 2026 at 17:57:03 UTC in [commit e8e736b912](https://github.com/rmusser01/tldw_server/commit/e8e736b91208a3814c92c9df0c4fddb1d493ca0a). On the final PR commit `ea5020ffa48f7fdc65ff23203a469190bdbbf0cc`, `backend-required`, `frontend-required`, `security-required`, and `frontend-license-policy/trusted/dev` passed. GitHub marked `container-build-check`, `coverage-required`, `e2e-required`, and `E2E Critical (Tier 1 + Journeys)` skipped. [Final CI checks](https://github.com/rmusser01/tldw_server/pull/3477/checks)
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Restored PDF extraction, per-chunk analysis progress, per-page VLM cancellation and a guarded media-save boundary. The current one-screen workflow retains and reconciles server outcomes after a stop request. The shared request scope allows a positive per-job DELETE ID. Hooks and checks reuse the existing Jobs lease and retry policy and preserve STT, document ingestion and queued upload cleanup.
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
