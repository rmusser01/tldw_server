---
id: TASK-16067
title: Remediate WebUI /flashcards & Study Ecosystem UX audit findings across Horizons
  0-2
status: Done
labels:
- webui
- flashcards
- ux
- srs
- adr
- backend
references:
- Docs/ADR/144-flashcards-study-ecosystem-ia-srs-and-lifecycle-boundaries.md
- Docs/Design/Flashcards.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implement ADR-144 and address all HCI/UX and backend-to-UI audit findings for /flashcards and the cross-route study ecosystem (/quiz, /notes, /media, /research-workspace, /document-workspace, extension sidepanel) across Horizons 0, 1, and 2: 4-tab IA (Study | Library | Create | Transfer), Focus Mode review, atomic single-step review undo, Suspend/Unsuspend/Bury & leech recovery, FSRS telemetry + leech/fuzz + versioned FSRS-4.5/5 math, Scope: All workspace visibility default, missing lifecycle UIs (Deck Delete, Study Packs jobs/detail/regenerate, Source Review Plans list/delete, Deck Sharing gated to multi-user), ADR-083 BYOK alignment for Flashcards Generate & Study Packs, Image Occlusion studio fixes, a11y/mobile/contrast fixes, and cross-route ecosystem unification.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 ADR-144 created and indexed in Docs/ADR/README.md; Docs/Design/Flashcards.md updated
- [x] #2 Horizon 0 quick wins complete: duplicate nav pills removed, dashboard/analytics deduplicated, learning readyCount fixed, stranded ImportExport headings fixed, keyboard/a11y/contrast/window.confirm/mobile drawer overflow fixed, ManageTab workspace catch-22 & StudioPane deck scoping fixed
- [x] #3 Horizon 1 complete: Active Review Focus Mode, 4-tab IA (Study | Library | Create | Transfer) with legacy URL aliases, Scope: All workspace visibility default, Deck Delete, Study Packs Library/Jobs/Regenerate, Source Review Plans Manager, Image Occlusion coordinate/canvas/pointer/upload fixes, Study Assistant slide-over + TTS stop + typed fact-check
- [x] #4 Horizon 2 complete: atomic server-side single-step review undo, Suspend/Unsuspend/Bury + suspended filter + leech parity, FSRS stability/difficulty/retrievability + fuzz + versioned FSRS-4.5/5 engine, real server Trash restore, ADR-083 BYOK parity for Flashcards Generate & Study Packs, Deck Sharing multi-user UI, Extension Sidepanel unified Markdown/SRS reviewer, and cross-route /quiz /notes /media /document-workspace handoffs
- [x] #5 Backend pytest, frontend vitest, TypeScript typecheck, and Bandit touched-scope checks pass
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR check: ADR required: yes; ADR path: Docs/ADR/144-flashcards-study-ecosystem-ia-srs-and-lifecycle-boundaries.md; establishes durable 4-tab /flashcards IA, Focus Mode rules, atomic review undo, FSRS versioned scheduling & leech/suspend APIs, default Scope: All workspace visibility, BYOK parity (ADR-083), and cross-route study ecosystem boundaries.
Live UAT against origin/dev worktree (127.0.0.1:3014 + 127.0.0.1:8014): verified all 7 scenarios (4-tab IA, unified workspace deck visibility + Personal filter, Focus Mode review + atomic undo + slide-over Study Assistant, Library sub-views + server Trash restore + FSRS-6 Scheduler settings, Create vs Transfer separation, /quiz <-> /flashcards alignment, and 390x844 mobile responsive). Fixed 5 UAT findings in-worktree: unmount AntD Tabs nav bar in Focus Mode via renderTabBar, move flashcards-tab-actions into responsive renderTabBar flex layout so mobile 390px renders all 4 tabs without ellipsis/clipping, wrap Library/Create segmented and ManageTab filter/sort bars for mobile, add Image Occlusion to + Create menu, and fix dark-mode contrast in Scheduler selected deck and ImportPanel help collapse. Re-verified live (7/7 PASS), Bandit (0 issues), tsc (0 errors in touched files), pytest (exit 0), Vitest (156/156 on patched suites), and backlog CI checks.
Renumbered from TASK-16054 to TASK-16067 to avoid Backlog ID collision with open PR #2538.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Implemented ADR-144 and remediated all WebUI /flashcards & Study Ecosystem HCI/UX and backend-to-UI audit findings across Horizons 0-2: locked 4-tab IA (Study | Library | Create | Transfer) with full legacy deep-link aliases; Active Review Focus Mode with calm top bar, Bury/Suspend actions, slide-over Study Assistant, and atomic server-side single-step review undo; FSRS stability/difficulty/retrievability telemetry, leech auto-suspend & fuzz parity, and versioned FSRS-5 math behind per-deck fsrs_version; unified Scope: All workspace deck visibility default; full lifecycle UIs for Deck Delete, Deck Sharing (multi-user gated), Study Packs Library/Jobs/Regenerate/Delete, Source Review Plans Manager, and server-backed Trash restore; ADR-083 BYOK quota parity for Flashcards Generate and Study Packs; Image Occlusion canvas/coordinate/mask-mode/pointer/clipboard/drop fixes; and cross-route alignment across /quiz, /notes, /document-workspace, /research-workspace StudioPane, and the extension sidepanel. Verified with backend pytest (214 passed, 8 skipped, 0 failed across endpoint integration, ADR-144 SRS lifecycles, and timestamp contracts), Bandit (0 issues across all 8 touched Python files), TypeScript typecheck (0 errors in touched files), and Vitest across Flashcards (98 files), Quiz, StudySuggestions, DocumentWorkspace, ResearchWorkspace StudioPane (71/71), and extension sidepanel (60/60).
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
