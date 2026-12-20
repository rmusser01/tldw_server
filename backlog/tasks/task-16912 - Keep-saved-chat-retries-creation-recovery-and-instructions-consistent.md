---
id: TASK-16912
title: Keep saved chat retries, creation recovery and instructions consistent
status: Done
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Address #3610, #3609 and #3608 in order on dev, then verify #3107 without changing queued #5831.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Explicit Stop during a saved-question retry preserves review without treating real failures as cancellations.
- [x] #2 Live creation does not warn prematurely and uncertain outcomes remain recoverable.
- [x] #3 Plain native reply actions respect ordinary settings and instructions; character safeguards remain intact.
- [x] #4 Record integrated #3107 verification and remaining limits.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan: IMPLEMENTATION_PLAN_chat_reliability_3610_20261219.md. ADR required: no; restore existing UI and request behavior, no new persistence or API contract. ADR-049 history selection, ADR-151 WebUI, ADR-059 tracking.
Dev 5c79c5e4dd4, separate branch codex/chat-reliability-3610-20261219. #3610: reproduced Aborted after Stop vs real 502; use explicit Stop marker, owner and abort checks after settlement, keep accepted input. Both cases passed plus character Stop. #3609: both held creates showed recovery prematurely. Limit hiding to the live operation through binding; durable reads and duplicate guard unaffected. Failure also exposed generic Try again, fixed with existing safe recovery copy. Focused 2 passed, creation storage 23 passed. #3608: reproduced settings refusal and missing instructions in 8 cases. Follow-up failures were stale user-only image/regeneration expectations and an unsupported server fixture. Reassessed both send modes against stored ownership, existing normal settings and reviewed prompt helpers. Kept action metadata, stale guards, server capabilities, images and character restrictions. Full hook and scene run 745 passed; extra selection 24 passed including selected prompt and character Stop. #3107 verification underway. No queue, native, provider, migration or live service actions.
Final verification: Vitest serialized reports in /private/tmp/chat-reliability-3610-20261219-{integration,shared,hooks}.json reconciled 39 distinct files, 1870 passed (65 Playground + 1058 shared + 747 hooks), no failure/pending/todo. The Playground run overlapped final owner-fence tightening; separate final 5-case Retry and Continue check passed (not counted twice). CC-02/CC-N2 provider error and Switch model, CM-N1 simulated 60 s first token, CM-06 elapsed and accessible waiting, CM-02 early and partial Stop, CM-03 output-limit recovery and sidepanel Continue. Decision 23 in Docs/Development/2026-11-12-ux-burndown-plan.md: client-settled server chats may still lose model and length on reload, deferred to open #3182, no change to D7 metadata authority. Component/integration fixtures, not live browser, extension, provider or hosted CI. Frontend and strict tsc exit 0. Import cycles and boundaries no failures. Initial touched lint flagged 1 line over limit and two new test warnings; fixed. Final matched ESLint on all 15 touched TS/TSX files: no new diagnostics, existing findings remain. Security: custom parameter refusal, prompt ownership, scope/abort and duplicate protections retained; Bandit not applicable to TypeScript and task Markdown only. No new ADR required. Own four-stage plan completed and removed per repository policy.
PR #5904 shared TASK-16896 with #5902. Reproduced the duplicate and kept the earlier Persona task number in place.
Verified 1,870 UI cases across 39 files on the submitted code. ESLint reported no errors on the 15 changed TypeScript files. The task ID check passed with #5902 and on this branch after renumbering. These are simulated UI checks. No live browser or provider run was added.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Resolved #3610, #3609 and #3608 locally; checked #3107 against shared behavior and recorded the approved #3182 limitation. No GitHub issue or #5831 queue changes.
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
