# ADR-141: Watchlists 5-Tab Cadence IA, Canonical Templates Boundary, and Legacy Alert Router Removal

**Status:** Accepted
**Date:** 2026-12-05
**Backfilled from:** not backfilled
**Decision owner:** Repository owner (product decisions 1–5)
**Related task:** TASK-16049
**Related spec/plan:** `IMPLEMENTATION_PLAN_watchlists_ux_remediation.md`

## Decision

Establish `/watchlists` around a single 5-tab cadence-aligned Information Architecture (`Briefing`, `Updates`, `Alerts`, `Reports`, `Setup & Health`) with an optional `"Flat tab bar"` workspace preference, unify Templates and scheduled recurring synthesis ownership between `/watchlists` and `/collections`, delete the unmounted legacy `watchlist_alert_rules.py` router, and standardize server-backed overview, run-filtering, and WebSocket contracts.

## Context

An independent HCI/UX and backend-to-UI audit of `/watchlists` (`TASK-16049`) identified severe cognitive and structural friction caused by mixing daily reading, CTI/OSINT analysis, and pipeline operations across five stacked chrome layers and four conflicting navigation implementations (`Progressive`, `Show all views` buried in Help, leftover `iaExperimentEnabled`, and Mobile grouped drawer). Simultaneously:

- `/watchlists` and `/collections` (`/reading`) shipped duplicate Template lists (with conflicting format color coding) and duplicate scheduled digest/briefing surfaces with no cross-link.
- `tldw_Server_API/app/api/v1/endpoints/watchlist_alert_rules.py` and its ChaChaNotes-backed store remained unmounted dead code (`Docs/Architecture/watchlists.md` Gotcha #1).
- Client-side overview aggregation issued 10+ requests every 30s, omitted `partial` runs from attention lists, and live WebSocket streaming stripped structured `stats.source_statuses` (violating ADR-109).

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Keep `Feeds` top-level and nest `Activity` inside `Updates` | Rolls operational run-error badges onto the Daily Reader's `Updates` tab and forces operators/readers to share mixed chrome. |
| Keep separate Template libraries and schedulers in `/collections` and `/watchlists` | Creates permanent mental-model drift and duplicated authoring UX across two adjacent routes. |
| Mount legacy `watchlist_alert_rules.py` alongside Watchlists content alerts | Splits alerting across ChaChaNotes DB and Watchlists DB; future ops alerting should live on unified Watchlists DB + `/notifications`. |
| Build a full Recycle Bin for soft-deleted Watchlists immediately | Premature complexity; aligning Undo toast duration to backend `restore_window_seconds` plus an `"Archived"` filter pill in `AllWatchlists` covers immediate needs. |

## Consequences

1. **Navigation & IA:** `/watchlists` renders `Briefing`, `Updates`, `Alerts` (`Inbox | Rules | Tracked Topics`), `Reports` (`Briefings | Templates`), and `Setup & Health` (`Feeds | Monitors | Activity`) by default, retiring `iaExperimentEnabled` and the persistent full-width `WatchlistsHealthBar`. Full-time operators can toggle `"Flat tab bar"` from the workspace `⋯` menu.
2. **Progressive Disclosure by Intent:** Briefing setup defaults to clean Written Briefing settings; Audio Show / Cast / Target Minutes fields appear only when audio briefing is enabled or an audio/news preset is chosen.
3. **Ecosystem Ownership:** `/watchlists` owns scheduled recurring monitoring and synthesis; `/collections` (`/reading`) focuses on personal saved reading, highlights, and on-demand compilation while sharing one canonical Template library with `/watchlists`.
4. **Single Alerting Architecture:** The unmounted legacy ChaChaNotes-backed `watchlist_alert_rules.py` and `watchlist_alert_rules_db.py` modules are deleted; live alerting uses Watchlists content alerts and `/notifications`.
5. **Backend Contracts:** `GET /api/v1/watchlists/overview` provides server-aggregated health/attention counts; `GET /api/v1/watchlists/runs` accepts exact `status` filtering; `GET /api/v1/watchlists/runs/export.csv` scopes by `watchlist_id`; `WS /runs/{id}/stream` keeps `"pending"` open and clients preserve structured `stats.source_statuses`.

## Follow-up

- `TASK-16049` tracks Horizons 0–2 implementation, contract test updates, and Bandit/vitest/pytest verification.
- Related governing decisions: [ADR-109](109-watchlists-partial-runs.md), [ADR-116](116-watchlists-feed-auto-pause.md), [ADR-151](151-webui-chat-workbench-consolidation-and-offline-shell.md).
