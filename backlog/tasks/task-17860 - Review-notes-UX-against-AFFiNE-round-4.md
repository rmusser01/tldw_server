---
id: TASK-17860
title: Review notes UX against AFFiNE (round 4)
status: Done
labels:
- notes
- ux
- docs
references:
- Docs/Design/2026-12-23-notes-ux-review-affine.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Why: the owner asked which further improvements, UX enhancements and redesign would let the WebUI /notes page compare favourably with AFFiNE, counting the PRs that already exist. What: a round-4 review report at Docs/Design/2026-12-23-notes-ux-review-affine.md that compares /notes (dev plus the armed round-3 PR #5954) with AFFiNE's web app, lists what merged PRs, open PRs and open issues already cover, and ranks the findings nothing covers yet. ADR required: no. The report only proposes; the editor change it discusses stays gated by ADR-142 and ADR-031 and would need its own ADR before any work starts.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The report compares /notes with AFFiNE's web app area by area and says how each side was observed
- [x] #2 Each finding has an id, a severity, an effort, an evidence tag and a proposed fix
- [x] #3 The report lists the merged PRs, open PRs and open issues it counted as already covering an improvement
- [x] #4 The report lists the decisions that need the owner
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR check: ADR required: no. This is a review report; it proposes work and changes no architecture. The editor decision in section 9 of the report will need an ADR when it is taken (ADR-142 consequence 4, ADR-031).
This task was first filed as TASK-17791. That file was lost uncommitted when its worktree was removed on 2026-12-24, and TASK-17791 also belongs to the Writing Playground row task, so it was recreated under a new id.
Verification (2026-12-24): live run of /notes, 7 of 7 Playwright tests passed (frontend 3b3951bd59f, backend cad4e76a081, Chromium, 1440x900 and 390x844). It confirmed every finding it could test and overturned none. Specs, screenshots and measurements are in ux-audit/notes-affine/ (gitignored). Section 10 of the report lists the findings that rest on code alone.
Bandit: skipped, docs only, no code touched.
Renumbered from TASK-17846 before the first push: that id is used by a scheduled-question task on another branch.
Independent review (2026-12-24, Opus): no critical issues, 9 important and 10 minor, all accepted and fixed in the report. AF-NAV-03 (Timeline description) was withdrawn because PR #5896 already fixes it, so the report has 14 findings (1 P1, 8 P2, 5 P3). Row density and remembered pane widths moved to the already-claimed table (#3132, #3116, #3114, #3131). The descriptions of all open Notes PRs were then read for further overlaps.
Second independent review (2026-12-24, Opus, on 062493f7aa4): no critical issues, 3 important and 5 minor, all accepted and fixed. The claim that AFFiNE has nothing like cited answers was wrong and is removed; open PR #3226 (structured source notes) is now counted; AF-VIS-03 and decision 3 say that Write stays the Markdown editor. The live-run specs record measurements and contain no assertions, so 7 of 7 passed means the run completed; the findings were checked by reading the records and screenshots.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Wrote Docs/Design/2026-12-23-notes-ux-review-affine.md: /notes compared with AFFiNE area by area, what merged PRs, open PRs and open issues already cover, 14 new findings (1 P1, 8 P2, 5 P3), what not to copy, a ranked plan and 6 owner decisions. Checked on a running /notes on 2026-12-24 and corrected after an independent review.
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
