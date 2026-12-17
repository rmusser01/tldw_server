---
id: TASK-16483
title: RPG - Read a single fenced JSON reply from the live GM
status: Done
labels:
- rpg
- frontend
- ai
dependencies:
- TASK-16527
references:
- Docs/superpowers/plans/2026-12-15-rpg-post-move-postgres.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The live model returned a valid GM narration inside one Markdown JSON block. Accept that container in the RPG GM panel while retaining the same review, schema and size checks.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Reproduce the observed output and accept one complete JSON fence in addition to plain JSON.
- [x] #2 Reject extra text, multiple blocks, malformed and unauthorized output. Verify a real model turn in the UI.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. The existing linked conversation and review contract in Docs/ADR/346-rpg-roleplay-link.md stays unchanged. Encountered during TASK-16481.
A failing test reproduced a null result on an otherwise valid GM reply. Added one anchored JSON fence to the existing strict parser. Verified 118 RPG UI tests, scoped TypeScript, ESLint and Prettier. A live Qwen response appeared in the panel after the change. The parser continued to refuse invalid actor updates. UI-only change, no Python code for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Accept one Markdown JSON block while retaining the size bound, whole-object schema and human review. No partial extraction or automatic mutation.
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
