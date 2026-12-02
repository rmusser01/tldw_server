---
id: TASK-15739
title: Index chat comparison replies once per timeline rebuild
status: Done
labels:
- webui
- chat
- performance
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Long compare-model histories rescan all messages once per comparison prompt. The shared chat and model playground repeat this work. Preserve each surface’s message visibility and mixed-history semantics while making timeline grouping linear.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 At 50, 100, 250 and 500 comparison groups, both timelines visit each message a bounded number of times.
- [x] #2 Preserve ordinary, orphan, duplicate parent, mixed-format and image message order on both surfaces, including a newly appended reply.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Source audit TASK-15723.122 in PR #3732. At dev 0cb8fe10 both live builders still rescan the message array for each parent. Open PRs #3071 and #3269 also retain both scans in the chat timeline. ADR assessment: no new decision. This is a render-time index with the existing chat visibility, ordering and persistence contracts.
On both original dev builders, eight size regressions failed. With 50, 100, 250 and 500 three-message groups, history reads fell from 7,650, 30,300, 188,250 and 751,500 to 150, 300, 750 and 1,500. Separate deterministic comparison of 6,000 mixed histories on each surface found identical output in all 12,000 comparisons, including interleaved clusters, orphans, legacy types and hidden image prompts.
All 70 focused cases passed. Across both playground directories, 2,085 of 2,086 tests passed. The sole failure in VirtualChatTimeline.lifecycle.test.tsx reads requestAnimationFrame on a null owner window; it reproduced in isolation on both dev and this branch. Scoped TypeScript passed. ESLint had zero errors and the same 19 existing warnings in the two callers. The new helper and regression tests had no lint warnings. Bandit is inapplicable to these TypeScript files. No API or storage schema changed.
Implementation and verification are available in PR https://github.com/rmusser01/tldw_server/pull/3748 against dev.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Chat and Model Playground now build comparison groups in one pass per changed history. Each keeps its established image and legacy-message behavior, grouping order and streaming updates.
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
