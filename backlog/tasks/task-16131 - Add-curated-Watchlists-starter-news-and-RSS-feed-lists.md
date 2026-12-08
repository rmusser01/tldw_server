---
id: TASK-16131
title: Add curated Watchlists starter news and RSS feed lists
status: Done
labels:
- watchlists
- onboarding
- rss
- ui
references:
- Docs/superpowers/specs/2026-12-07-watchlists-starter-lists-design.md
- Docs/superpowers/plans/2026-12-07-watchlists-starter-lists.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Ship a YAML-backed curated catalog of reliable public news and research RSS starter packs (overrideable via WATCHLISTS_STARTER_LISTS_FILE with optional extends_default merge), expose GET /api/v1/watchlists/starter-lists and POST /api/v1/watchlists/starter-lists/{pack_id}/apply (plus optional read-only MCP tool watchlists.starter_lists.list), and integrate StarterListsBrowser / StarterListsModal into WatchlistSetupWizard, Feeds empty state, Feeds tab toolbar, and Command Palette.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Ship validated watchlist_starter_lists.yaml with 7 core news and research packs verified against fetch_rss_feed, plus dynamic mtime-cached loader supporting WATCHLISTS_STARTER_LISTS_FILE, extends_default merge, and size/count bounds
- [x] #2 Add GET /api/v1/watchlists/starter-lists (zero DNS/HTTP I/O, normalized already_subscribed and already_in_watchlist flags) and POST /api/v1/watchlists/starter-lists/{pack_id}/apply with strict pre-mutation validation, non-clobbering duplicate merge, and SetupWizard-parity optional starter monitor
- [x] #3 Add StarterListsBrowser (embedded inline in WatchlistSetupWizard with zero stacked modals) and StarterListsModal (accessible from Feeds empty state extraActions, Feeds toolbar, and Command Palette) with account-switch guard and onboarding telemetry
- [x] #4 Add opt-in Helper_Scripts/verify_watchlist_starter_lists.py maintainer link-rot checker and document WATCHLISTS_STARTER_LISTS_FILE in Docs/Operations/Env_Vars.md
- [x] #5 Add backend catalog/API unit tests, env-vars ratchet verification, and frontend Vitest tests covering filtering, checkbox defaults, target modes, monitor toggle, and terminology contracts
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR check: ADR required: no. Governing ADRs: ADR-018, ADR-020, ADR-026. Follows existing YAML catalog (user_profile_catalog.yaml) and Watchlists REST/UI conventions without changing durable architecture rules. Spec: Docs/superpowers/specs/2026-12-07-watchlists-starter-lists-design.md
Spec audited against live codebase (including shipped TASK-16073 & TASK-16075): added WatchlistsDatabase.list_source_urls/find_active_watchlist_by_name, shared _register_watchlist_job_schedule helper, 23rd MCP tool categories/count ripple, Step 1 wizard 2-tab inline StarterListsBrowser, 18-locale sync, typed starter_pack_applied telemetry event, and live RSS verification CLI. Implementation plan written (6 TDD tasks).
Renumbered from TASK-16076 to TASK-16131 after checking origin/dev and open PRs (overall max 16127).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Implemented curated Watchlists starter news and RSS feed lists: shipped 7-pack / 44 live-verified public RSS YAML catalog (watchlist_starter_lists.yaml), mtime-cached Pydantic v2 loader (starter_lists.py) with config_sections/watchlists.py WATCHLISTS_STARTER_LISTS_FILE override + extends_default merge, live verifier CLI (Helper_Scripts/verify_watchlist_starter_lists.py), WatchlistsDatabase list_source_urls/find_active_watchlist_by_name + starter_pack_applied telemetry acceptance, GET /starter-lists & POST /starter-lists/{pack_id}/apply endpoints with shared _register_watchlist_job_schedule, 23rd MCP tool watchlists.starter_lists.list, reusable StarterListsBrowser + lazy StarterListsModal, inline WatchlistSetupWizard starter-pack mode, SourcesTab/Command Palette/WatchlistsPlaygroundPage entry points, and full 18+21 locale sync. Verified with 107+ backend tests, 230+ frontend tests, Bandit -ll (0 issues), live 44/44 feed verification, and lint ratchets.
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
