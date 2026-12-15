---
id: TASK-16035
title: 'Phase 2A: Build unified actionable Action Center decoupled from Personalization
  opt-in'
status: Done
labels:
- webui
- ux
- notifications
- automations
- phase-2
dependencies:
- TASK-16034
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Address P0-2 and Product Decisions #4 and #5: decouple Home shell, Notification Triage, Automations, Reading/Notes Resume, and Personas from Personalization opt-in (Personalization gates only Reflections, Derived Goals, Knowledge Cards, Proactive Nudges). Build shared headless useHomeTriageStream hook unifying Notifications + Scheduled Task Results/Failures + pending approvals sorted by urgency, and ActionCenterPanel with filter tabs (All, Urgent/Needs Action, Automations, Reflections & Mentions) and inline optimistic actions (Mark read, Snooze 15m/1h/Tomorrow, Dismiss with Undo toast, Retry failed task, Mark reviewed, Approve/Reject, Mark all read), capped at 6-8 rows with Load more and /notifications + /scheduled-tasks links.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Notifications, Automations, Reading/Notes, and Personas load on Home even when Personalization is disabled or unavailable
- [x] #2 ActionCenterPanel unifies Notifications and Scheduled Task signals with All / Urgent / Automations / Reflections filter tabs
- [x] #3 Inline actions work optimistically: Mark read, Snooze (15m/1h/Tomorrow), Dismiss with Undo, Retry failed scheduled task, Mark reviewed, Approve/Reject, and batch Mark all read
- [x] #4 List caps at 6-8 visible rows with inline Load more and footer links to /notifications and /scheduled-tasks
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR check: ADR required: no (governed by Docs/ADR/096-webui-home-control-center-and-multi-persona-hub.md).
Governing ADR renumbered to Docs/ADR/137-webui-home-control-center-and-multi-persona-hub.md (TASK-16032).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Completed Phase 2A: decoupled useCompanionHomeData & notifications from Personalization opt-in (Decision #5), enriched ScheduledTaskAutomationHomeItem with taskId/resultId/notificationId/retryAvailable/reviewAvailable, returned raw notifications from useScheduledTaskHomeSignals, and built headless useHomeTriageStream + ActionCenterPanel with filter tabs, Mark read, Mark all read, Snooze (15m/1h/Tomorrow) + cancel undo, Dismiss + 5s Undo, Retry run, Mark reviewed, Approve/Reject, capped pagination + Load more, and Notifications/Scheduled Tasks footer links. Verified 3 Vitest files (20 tests) passing.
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
