---
id: TASK-16350
title: 'GitHub #3132: Use shared typography in the Chat agent Scoped Approval card'
status: Done
labels:
- frontend
- accessibility
- github-3132
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- https://github.com/rmusser01/tldw_server/pull/4943
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Apply the N25 type and control scale to the Scoped Approval card. Keep the tool name and policy fingerprint legible on narrow screens and preserve the exact arguments in a scrollable preview.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The approval title and metadata use shared body and caption roles. Arguments use 18 px monospace lines and decision controls have 32 px minimum targets.
- [x] #2 Long names and fingerprints wrap and wide argument lines scroll inside the preview. Actions fit the narrow composer and have visible keyboard focus.
- [x] #3 Verify the exact argument display and existing decision, revocation, stale, and expired states with synthetic data and mock handlers.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. ADR-140 governs scoped approval and attempt fencing, and ADR-151 governs the adaptive Chat workbench. The presentation update follows those decisions. Base a14e5fb3fcf1d27cea33869aa69a34192d15ed37.
The Scoped Approval card uses shared body and caption typography, tabular countdown text, and 32 px action targets. Long tool names and fingerprints wrap, and the exact JSON arguments use 18 px monospace lines with horizontal scrolling inside the preview. Each action has a visible keyboard focus ring.

The focused Vitest assertion and the 320 px Chrome fixture reproduced the old typography and overflow. All 20 focused tests and scoped ESLint passed after the update. Chrome fixture checks passed at 320 px and 760 px in both themes, plus stale, expired, and empty states. Synthetic fixtures verified exact arguments, internal scrolling, keyboard focus, and the existing deny, approve, and revoke callbacks without running tools.

The UI type checker reports the same 32 diagnostic messages as the dev base. One pre-existing diagnostic in the shared test file moved three lines. Bandit completed on the touched scope and reported zero Python lines. The shared file patches from PRs #4703, #4714, and #4739 apply cleanly. The requester waived the human change summary.
Renumbered before publication because PR #4772 already uses TASK-16344. Rebased the Scoped Approval branch on dev at 5ad4cb90059e03b0f949a9919c176f33bf2c62f0.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [x] #1 Acceptance criteria completed
- [x] #2 Tests or verification recorded
- [x] #3 Documentation updated when relevant
- [x] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [x] #6 Known skips or blockers documented
<!-- DOD:END -->
