---
id: TASK-16361
title: Preserve decimal Kokoro mix weights and reject oversized saved numbers
status: Done
labels:
- review
- tts
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Review of PR #4466 found valid small weights rejected by recipe serialization and oversized integers escaping validation.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Small weights round trip for single and multiple voices without exponents or rounding
- [x] #2 Oversized weight and speed fail input validation
- [x] #3 PyTorch discovery reflects an installed voice directory when an ONNX bundle is also configured
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Review https://github.com/rmusser01/tldw_server/pull/4466 using Docs/superpowers/plans/2026-12-09-kokoro-voice-mixer.md. No ADR needed for enforcing the existing decimal grammar.
Include the parked discovery mismatch found in #4466 and the frontend end-of-file check.
Seven regressions reproduced. Fixed exponent formatting, precision loss, validation overflow and PyTorch voice directory priority. Removed the flagged blank line. The backend selection passed 110 cases including real ONNX speech. All 87 shared UI tests passed and both route sets select the same playground modes. PyTorch uses test doubles and no installed-extension browser session was run. No new Ruff or Bandit issues against fb37d5b339.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Preserved precise decimal recipes, rejected overflow as invalid input, and aligned PyTorch discovery with the installed voice directory. All three endpoint integration cases passed with Python 3.12 after a system file-limit interruption. Also verified 110 backend tests and 87 shared UI tests. See PR #4466.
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
