---
id: TASK-16719
title: Share literal Chat tool-call previews in the transcript, log and approvals
  (#3132 N26)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Clip commands, messages and compact result previews without slicing Unicode characters or interpreting literal tool text as Markdown. Keep full arguments available.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use the shared plain-text clipper for shortened tool argument and output previews
- [x] #2 Preserve literal text, full arguments and structured tool result rendering
- [x] #3 Exercise native keyboard expansion and Unicode boundaries at narrow and desktop widths
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuse the shared literal text clipper at the existing display limits. Preserve approval behavior, structured result summaries, and the expanded arguments.
Shared UI vitest run --maxWorkers=1 ToolCallBlock.recipe-card.test.tsx tool-previews.test.tsx sidepanel-agent.approval-focus.test.tsx tool-results-replay.guard.test.ts plain-text-preview.test.ts failed on all four new cases before the change, then passed 107 tests. Playwright Chrome node /private/tmp/verify719.cjs at 320 and 1440px verified Unicode clipping, literal text in all three components, keyboard expansion, tab focus in overflowing arguments and full log results using synthetic inputs. No live tool execution or approval. Frontend node scripts/check-shared-hooks.mjs, tsc -p tsconfig.strict.json, node scripts/check-strict-ts-ratchet.mjs and scoped tsc --noEmit -p /private/tmp/probe719.json passed. No Python changes for Bandit. No workflow changes requiring documentation.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Clip tool previews at whole characters using the shared text utility and mark shortened JSON results. Keep the existing preview limits, expanded arguments and structured result rendering.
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
