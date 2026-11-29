# Watchlists follow-ups (TASK-15721..15726)

## Stage 1: Feed health and auto-pause (15721, ADR-116)
**Goal**: last successful check, plain reason, visible auto-pause, Resume that resumes.
**Success Criteria**: task ACs; `run_watchlist_job` stays under its size ceiling.
**Tests**: `test_feed_auto_pause.py`, sourceStatus, overview, SourcesTab, SourceSeenDrawer.
**Status**: Complete

## Stage 2: Audio provider check (15722)
**Goal**: audio options state when no speech provider is ready; unknown never blocks.
**Success Criteria**: wizard, monitor form and report builder share one check.
**Tests**: hook and each caller.
**Status**: Complete

## Stage 3: Watchlist switcher (15723)
**Goal**: unread and problems per list; "All watchlists" summary view.
**Success Criteria**: one request; URL and last-used behaviour unchanged.
**Tests**: DB counts (SQLite, Postgres), endpoint, switcher, page.
**Status**: Not Started

## Stage 4: Story grouping (15724)
**Goal**: group a page of updates by shared claim cluster or near-identical headline across feeds.
**Success Criteria**: off by default, remembered; keyboard and batch actions unchanged.
**Tests**: grouping function, endpoint, reader list.
**Status**: Not Started

## Stage 5: E2E specs (15725)
**Goal**: watchlists-demo-readiness and watchlist-ingest-notify pass against the live page.
**Success Criteria**: specs drive current dialogs; no assertion weakened to pass.
**Tests**: the specs.
**Status**: Not Started

## Stage 6: Translations (15726)
**Goal**: copy added or reworded since 75cdce7a29, plus this branch, in 17 languages.
**Success Criteria**: placeholders and plurals match; contract test.
**Tests**: locale contract.
**Status**: Not Started

## Stage 7: Verify
**Goal**: everything that references changed code, not just Watchlists: tests/Docs, tests/CI, shards, published docs, live walk.
**Status**: Not Started
