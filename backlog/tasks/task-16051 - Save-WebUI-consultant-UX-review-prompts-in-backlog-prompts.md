---
id: TASK-16051
title: Save WebUI consultant UX review prompts in backlog/prompts
status: Done
labels:
- docs
- ux
- webui
- prompts
references:
- backlog/prompts/README.md
- backlog/prompts/2026-12-05-ux-review-chat.md
- backlog/prompts/2026-12-05-ux-review-watchlists.md
- backlog/prompts/2026-12-05-ux-review-notes.md
- backlog/prompts/2026-12-05-ux-review-media.md
- backlog/prompts/2026-12-05-ux-review-research-workspace.md
- backlog/prompts/2026-12-05-ux-review-flashcards.md
- backlog/prompts/2026-12-05-ux-review-prompts.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Archive the seven Dec 2026 Senior HCI/UX Consultant review prompts crafted for WebUI pages (/chat, /watchlists, /notes, /media, /research-workspace, /flashcards, /prompts) under backlog/prompts/ for reuse in follow-up audit sessions.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 All seven consultant UX review prompts (/chat, /watchlists, /notes, /media, /research-workspace, /flashcards, /prompts) are saved as standalone Markdown files under backlog/prompts/ with an index README
- [x] #2 Backlog task ID uniqueness and canonical backlog-py formatting checks pass
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR assessment: no ADR required (reference prompt archive only; no architecture, API, persistence, or dependency change).
Verification (2026-12-05): Verified all 8 Markdown files under backlog/prompts/; backlog-py task normalize --check passed on TASK-16050; Helper_Scripts/ci/check_backlog_task_ids.py confirmed zero collisions for TASK-16050 (5 unrelated pre-existing duplicate task IDs exist in the working tree: TASK-13644/13645/13646/13854/13855). Bandit skipped (non-code Markdown documentation only). Known limit: offline sandbox prevented git fetch origin dev and gh pr list during ID allocation; confirm TASK-16050 is free against open PRs before publishing.
Renumbered from TASK-16050 to TASK-16051 after checking open PRs (TASK-16050 is used by an open PR).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Saved all seven Dec 2026 Senior HCI/UX Consultant review prompts (/chat, /watchlists, /notes, /media, /research-workspace, /flashcards, /prompts) and an index README under backlog/prompts/, tracked under TASK-16051.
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
