---
id: TASK-16008
title: 'Horizon 2.6: Safe/Full Semantic Trace Capture, /acp-playground Axe Gate, and
  Full Horizon 2 Verification'
status: Done
labels:
- webui
- chat
- traces
- qa
dependencies:
- TASK-16003
- TASK-16004
- TASK-16005
- TASK-16006
- TASK-16007
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implement H2.6 (D04-D06, ADR-098): add Dexie chatSemanticTraces store with mandatory credential scrubbing in BOTH Safe and Full views, optional PII masking in Safe, interactive Full confirmation modal, Safe/Full JSON export, bounded purge, and transition attribution (edit/retry/regen/compaction/fork) in Inspector Exchange History; register /acp-playground in stage4-axe-high-risk-routes.spec.ts; run full Vitest, Sidepanel regression, pytest, Bandit, tsc, scoped ESLint, backlog normalize, and live Light/Dark multi-viewport audit.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Inspector Exchange History provides Off/Safe/Full trace capture with credential filtering in both views, interactive Full confirmation modal, export, and purge
- [ ] #2 /acp-playground is registered in stage4-axe-high-risk-routes.spec.ts and full H2 automated + live Dark/Light verification passes
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Completed H2.6 and full Horizon 2 verification: Implemented Safe/Full Semantic Trace capture (semantic-trace-store.ts, PlaygroundSemanticTraceControls.tsx) with mandatory credential scrubbing in both modes, Safe body/PII redaction, interactive Full confirmation modal, JSON export, and bounded purge; registered /acp-playground in stage4-axe-high-risk-routes.spec.ts. Full verification passed: 27/27 backend pytest, Bandit 0 issues across all 10 touched Python files, 74/74 frontend Vitest files / 578/578 tests (incl. full Sidepanel regression & token guard), 4/4 stage4 axe helper tests, tsc --noEmit 0 errors on apps/tldw-frontend & 0 errors in H2 packages/ui files, scoped ESLint 0 errors across all 38 touched TS/TSX files, zero ChaChaNotes_DB schema drift, and live Light/Dark multi-viewport (1440x900, 1024x768, 390x844) audit on /chat and /acp-playground with 0 console/page errors.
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
