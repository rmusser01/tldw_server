---
id: TASK-16622
title: Align fenced code and catch arbitrary Tailwind rem sizes (#3132 N25)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The shared highlighted code block sets 0.9rem outside the type scale. Guard fixed rem utilities in the same way as pixel utilities while preserving relative em content and user preferences.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use the shared type scale for highlighted fenced code and check computed size and wrapping behavior in Chromium.
- [x] #2 Fail the Chat and Notes gate on arbitrary rem Tailwind sizes with variants, without flagging relative em or theme values.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses text-sm and the shared drift analyzer. Red guard missed all three rem forms then caught CodeBlock.tsx:483. Chromium found 12.25px code inside a 14px pre due to a second prose reduction. Fixed the provider selector. bunx vitest run --maxWorkers=2 drift-rules drift-cli CodeBlock Markdown.surfaces MarkdownPreview Markdown.inline-code chat-notes-color-classes.guard.test.ts passed 176 tests. WebUI bunx vitest run __tests__/components/font-size-markdown.test.tsx passed 2. ./node_modules/.bin/playwright test e2e/smoke/workspace-trials.spec.ts --project=chromium --workers=1 --retries=0 passed 3. Verified 14px code at 390 and 1440px, preserved 12.25px inline code and local horizontal scrolling, 17.5px at 125% scale. First full run timed out waiting 15s for the composer during compilation with the Chat heading visible. Asserted that heading and matched other Chat smoke tests’ 60s composer wait. Shared lint, strict and scoped TS, ratchet, copy lint, 10 copy tests and diff checks passed. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Keep fenced code on the shared scale without double shrinking it inside prose. Guard arbitrary rem Tailwind font sizes alongside pixel utilities while allowing em ratios and theme references.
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
