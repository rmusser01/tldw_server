---
id: TASK-18663
title: 'Remediate Workflows evaluation, subtitle, and audio adapter retroactive findings
  (#4876, #4875, #4871, #4869)'
status: Done
labels:
- workflows
- evaluation
- audio
- video
- retro-review
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Fix 7 Important retroactive review findings across Workflows evaluation, video subtitle, and audio adapters (#4876, #4875, #4871, #4869). ADR required: no (bug fixes preserving existing Workflows adapter contracts).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Fix EvalReadabilityConfig/ContextWindowCheckConfig null defaults and blank encoding fallback (#4876)
- [x] #2 Fix run_evaluations_adapter null action/eval_type fallback and GEval normalized score/metrics handling (#4875)
- [x] #3 Fix run_subtitle_generate_adapter cancellation/timeout handling and _inference.py guarded cancellation polling (#4871)
- [x] #4 Fix Workflows audio processing.py FFmpeg timeout/error observability and stderr capture (#4869)
- [x] #5 Targeted pytest suites and ruff/mypy/guard/bandit checks pass with zero new findings
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Verified: 242 passed, 1 deselected (postgres), 0 failed across 7 Workflows adapter pytest suites; ruff 6 files 0 new findings; guard_python_suppressions_and_todos.py PASS; mypy --base origin/dev 5 files 0 findings; bandit 0 new findings.
Pre-push review fixes applied: offline local_tokenizers fixture verified with empty TIKTOKEN_CACHE_DIR, _inference.py catches arbitrary DB/driver errors (DatabaseError/PoolTimeout) in active poll loop, ContextWindowCheckConfig normalizes blank model, eval.py deduplicated average_score fallback, processing.py tests stderr=None/truncation/audio_trim while preserving discard_output=True. Re-verified: 272 passed, 1 deselected (postgres), 0 failed across 8 Workflows suites; ruff 6 files 0 new; guard PASS; mypy 5 files 0; bandit 0 new.
Neon review fixes: renumbered TASK-17891 -> TASK-18663 to avoid origin/dev collision, restored _CANCEL_POLL_SECONDS=5.0 before fast_res sub-case to avoid CI flakiness, lowercased metric_name before normalize_geval_metric in eval.py (+ mixed-case Fluency test), clarified AC #4 scope (timeout/returncode observability with bounded stderr tail when present while preserving discard_output=True). Verified pytest, guard=0, ruff=0, TQT=None.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Remediated 7 Important retroactive review findings across #4876, #4875, #4871, and #4869 (EvalReadabilityConfig/ContextWindowCheckConfig null defaults & blank encoding fallback, run_evaluations_adapter null action/eval_type fallback & normalized GEval scores/metrics, subtitle_generate timeout_seconds/cancelled/TimeoutError propagation, _inference.py guarded cancellation polling, and audio processing.py FFmpeg timeout/error warning diagnostics). ADR required: no.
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
