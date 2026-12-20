---
id: TASK-16687
title: Explain library names and unknown trust warnings in Notes source history (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The Notes inspector exposes internal source and warning codes from retained Knowledge answers. Present readable labels without changing the retained record.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use translated library names and a readable fallback for unsupported sources.
- [x] #2 Keep recognized trust explanations and describe unknown warning codes safely.
- [x] #3 Verify the expanded history with keyboard, long text and a narrow screen.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses existing library translation keys and trust messages without changing retained metadata. Two red cases exposed library identifiers and a non-text result for an unrecognized warning. In apps/packages/ui, bunx vitest run --maxWorkers=2 KnowledgeNoteHistory trustState.test trustSummary sourceMetadata knowledge-note-provenance chat-notes-color-classes.guard passed 110/110 in seven files. English fallback keys match both clients. Isolated Playwright Chromium with the real component, English and Persian resources and each client Tailwind configuration passed at 320 and 1280px. Checked translated library label, one unknown warning, no codes in accessibility snapshot, keyboard focus, long unbroken excerpt, inert URL, copy denial, retry and stale feedback. node scripts/check-chat-notes-copy.mjs --all passed. In apps/tldw-frontend node scripts/check-shared-hooks.mjs passed 7024 files with zero failures, scoped tsc and tsc -p tsconfig.strict.json passed, node scripts/check-strict-ts-ratchet.mjs passed 30 files. git diff --check passed. Chromium used a simulated clipboard. No native screen reader session. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Show translated source names and distinct warning explanations in the Notes inspector. Unknown libraries and warnings get readable fallbacks without altering the saved source history.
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
