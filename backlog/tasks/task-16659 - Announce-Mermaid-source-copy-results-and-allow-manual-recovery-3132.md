---
id: TASK-16659
title: Announce Mermaid source copy results and allow manual recovery (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Inline Markdown diagrams and their previews currently show only a success icon and silently swallow denied clipboard writes. Share feedback and provide selectable source on failure.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Report success only after copying the source and ignore stale requests after close or replacement.
- [x] #2 A failed or unavailable clipboard offers a readable instruction and selectable source without moving focus or expiring during manual copy.
- [x] #3 Verify both the inline diagram and the preview, including keyboard and narrow layouts.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses the existing CopyStatus and useCopyFeedback primitives with persistent failure enabled only for the selectable Mermaid fallback. Eight regression cases failed first. bunx vitest run --maxWorkers=2 Mermaid Markdown.mermaid useCopyFeedback TableBlock CodeCopyButton CodeBlock chat-notes-color-classes.guard.test.ts passed 147/147 in 15 files. Chromium with compiled WebUI and extension themes at 320 and 1280 pixels passed eight inline and modal cases covering simulated clipboard denial, retained button focus, selection via Tab, fallback bounds and exact source on retry. Fixture used a synthetic SVG and clipboard. Five related English catalog values matched between clients. Shared lint (7015 files), strict tsc, strict ratchet (27 files), scoped tsc, full and differential copy lint, git diff --check passed. No backend or documentation changes needed. No screen reader listening performed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Announce copy results in inline and preview diagrams, ignore stale writes, and offer a persistent selectable source on clipboard failure.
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
