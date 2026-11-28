# Watchlists UX remediation (TASK-15695)

Source: live UX review of `/watchlists` on dev `75cdce7a29`. Scope is every P0, P1 and P2 finding.
The review's separate "Enhancements" list is out of scope unless an item is the fix for a finding.

## Design decisions
- **Partial runs**: new run status `partial` when sources failed but at least one produced a usable result. It briefs on what was
  collected and is never presented as success. All sources failing stays `failed` with no briefing. ADR required: yes
  (run-status contract, see Docs/ADR).
- **Views**: keep five primary tabs; Monitors, Activity and Templates become visible sub-views at the top of their parent tab
  instead of collapsed sections below it.
- **State**: selected Watchlist and view live in the URL; the last Watchlist is remembered for bare visits.
- **Setup names**: "Create Watchlist" (new) and "Set up briefing" (current). "Quick Setup", "Create pipeline" and "Test now" retire.
- **Wizard**: nothing is saved until the first test or activation.

## Stage 1: Truthful signals
**Goal**: Wrong or misleading statuses, times, counts and source tests are corrected.
**Success Criteria**: dead feed fails its test; future times read as future; error statuses look like errors; health is scoped;
page does not overflow; live runs are called "Run now" and confirm external delivery.
**Tests**: dateFormatters, sourceStatus, PipelineWizard source test, HealthBar scope, LatestBriefing, locale placeholder contract.
**Status**: In Progress

## Stage 2: Partial runs, diagnosis and ordering
**Goal**: One bad feed no longer cancels a briefing; failures name the source; Newest first is by publish date.
**Success Criteria**: partial status end to end; per-source table in run details; ISO and RFC-822 dates sort correctly.
**Tests**: test_watchlist_failure_bookkeeping, new published-date tests, RunDetailDrawer source results.
**Status**: Not Started

## Stage 3: Navigation and shell
**Goal**: Place is kept, controls are where users look, shortcuts do what they say.
**Success Criteria**: URL state; header create/edit/delete; first-run empty state; sub-views; one tour; working palette keys.
**Tests**: route-state, shell, command palette, shortcuts, tutorial contracts.
**Status**: Not Started

## Stage 4: Setup wizard
**Goal**: Setup saves nothing early, accepts many URLs, and never dead-ends on audio.
**Success Criteria**: cancel leaves nothing; multi-URL; scheme added; homepage feed discovery; audio off by default with an opt-out.
**Tests**: WatchlistSetupWizard, PipelineWizard, backend discovery.
**Status**: Not Started

## Stage 5: Reader, overview, tables and polish
**Goal**: Articles above the fold, one attention list, accessible tables, clear report/template/settings/alert copy.
**Success Criteria**: first article visible at 1440x900; j/k scrolls; axe clean on all tabs in both themes.
**Tests**: ItemsTab, OverviewTab, SourcesTab, OutputsTab, TemplatesTab, SettingsTab, AlertsTab.
**Status**: Not Started

## Stage 6: Verification
**Goal**: Gates green and the live page re-walked.
**Success Criteria**: Watchlists vitest + backend suites pass; live Playwright re-walk confirms each finding; docs updated.
**Status**: Not Started
