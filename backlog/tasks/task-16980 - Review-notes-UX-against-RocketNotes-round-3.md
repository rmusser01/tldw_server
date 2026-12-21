---
id: TASK-16980
title: Review /notes UX against RocketNotes (round 3)
status: Done
labels:
- notes
- ux
- docs
references:
- Docs/superpowers/plans/2026-12-19-notes-rocketnotes-remediation.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The owner asked for a UX review of /notes with rocketnotes.app as the reference. Round 2 (Docs/Design/2026-12-11-notes-ux-review-round2.md) closed the ADR-142 backlog; this round compares /notes on dev with RocketNotes's source-first study notebook (Today home, / block menu, quotes with page numbers, ask-your-sources, one to-do list, study status on notes) and ranks what to adopt. ADR required: no (a review document; any adopted change that alters ADR-142's zero-click blank draft gets its own ADR check).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Report in Docs/Design/ compares /notes on origin/dev with RocketNotes, each finding tagged Observed live / Verified in code / Backend-UI gap with file:line
- [x] #2 Findings ranked by severity and effort, with owner decisions called out
- [x] #3 Evidence (screenshots, measurements, drivers) kept in gitignored ux-audit/notes-rocketnotes/
- [x] #4 Remediation plan for the RN-* findings is written with the owner decisions
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Report written: 14 findings (RN-SRC-01..03, RN-WRI-01..04, RN-VIS-01, RN-NAV-01, RN-CMD-01, RN-HOME-01, RN-ASK-01, RN-TSK-01, RN-STU-01, RN-MOB-01); P1: RN-SRC-01, RN-NAV-01, RN-MOB-01. Live stack: dev f6f4aa681c7, backend :8012 on a copy of the round-2 lived-in DB, Next dev :8092, Playwright 1.65 Chromium. RocketNotes judged from its homepage only. Not committed; awaiting owner on PR and on the four decisions in section 8.
Owner decisions 2026-12-19 (report section 8): (1) resume cues in the empty draft: yes; (2) Save to Notes keeps making a new note, plus an option to pick an existing note; (3) Ask panel inside /notes (Inspector tab), not a hand-off; (4) save status gets prominence, Save & new moves to the overflow menu, a visible Save button stays at every width and is always clickable. ADR check for the follow-up plan: ADR required: no; the resume block keeps ADR-142's zero-click draft (read-only cues that vanish on input), the Ask tab extends the Inspector ADR-142 defines, and the flashcards source filter and Document Workspace page parameter are small additive API/URL changes.
2026-12-19: wrote the remediation plan (16 tasks in 5 stages, one PR). Deferred with reasons in the plan: the 'last saved passage' resume cue, palette recent/Tasks/Graph entries, and a filtered Flashcards view. Changed from the report: row checkboxes show on hover/focus/selection rather than in a selection mode. Still uncommitted; awaiting the owner's review and commit approval.
Renumbered from TASK-16909 on 2026-12-19: open PR #5916 already uses that id for an unrelated task. No commit ever carried the old id.
Definition of Done: verification is the live Playwright review (evidence in gitignored ux-audit/notes-rocketnotes/ of the review worktree) plus pre-commit on the documents. Bandit skipped: documentation and Backlog files only, no code touched. Known skips and deferrals are listed in the plan (last saved passage cue, palette recent/Tasks/Graph entries, filtered Flashcards view).
Renumbered from TASK-16920, which collided with open PRs; this branch's commit subjects were reworded to TASK-16980.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Reviewed /notes on origin/dev against rocketnotes.app. Docs/Design/2026-12-19-notes-ux-review-rocketnotes.md records 14 RN-* findings (P1: RN-SRC-01, RN-NAV-01, RN-MOB-01) with file:line evidence and the owner's four decisions (section 8). Docs/superpowers/plans/2026-12-19-notes-rocketnotes-remediation.md turns them into 16 tasks in 5 stages for one PR; each stage gets its own Backlog task when implementation starts.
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
