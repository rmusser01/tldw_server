---
id: TASK-18441
title: Improve /watchlists UX for feed item deletion, manual checks, briefing updates,
  and auto-scheduled feeds
status: In Progress
labels:
- watchlists
- ux
- frontend
- backend
references:
- Docs/superpowers/plans/2026-12-28-watchlists-ux-triage-briefings-scheduling.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Address user confusion on /watchlists around marking items read, deleting old/read feed items, manually refreshing feeds, updating/editing briefings, and newly added feeds not auto-updating on a schedule. Adds reversible soft-delete/batch-cleanup/restore for scraped_items, dynamic all_watchlist_sources monitor scope + orphaned schedule reconciliation, watchlist-wide check-now support, and cohesive UX across Updates, Feeds, and Briefing tabs.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Scraped items support single delete, batch/old-item cleanup (with dry-run preview, exclude_queued default, published_at||created_at age filter, SQLite/Postgres JSON ID binding), and undo restore while keeping seen_items dedupe intact
- [ ] #2 Monitors support dynamic all_watchlist_sources scope (default in guided flows) and backend scheduler reconciles orphaned scrape_jobs with wf_schedule_id IS NULL under ADR-322 fencing
- [ ] #3 Updates tab unifies Read/Unread terminology, surfaces Check feeds / Mark read / Clean up in an always-visible action bar with inline row actions, reader delete, auto-appearing selection bar, and stacked Undo notifications
- [ ] #4 Briefing and Feeds tabs surface Update briefing now, Edit briefing, Check feeds only / Check all feeds, and Not scheduled feed indicators with one-click attach/schedule
- [ ] #5 Backend pytest, frontend vitest, mechanical CI gates, and runtime verification pass
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR check: ADR required: no (links ADR-141, ADR-116, ADR-322, ADR-069; reuses watchlists deleted_at/restore_expires_at pattern and extends JobScope/SourcesCheckNowRequest additively). Design spec drafted at Docs/superpowers/specs/2026-12-28-watchlists-ux-triage-briefings-scheduling-design.md.
Implementation plan drafted at Docs/superpowers/plans/2026-12-28-watchlists-ux-triage-briefings-scheduling.md (8 TDD tasks covering DB soft-delete, API endpoints + check-now, dynamic scope + scheduler reconciliation, API types/services, Updates tab, Briefing tab, and Feeds/Monitors/Starter Packs).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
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
