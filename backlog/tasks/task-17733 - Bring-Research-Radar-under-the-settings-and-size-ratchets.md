---
id: TASK-17733
title: Bring Research Radar under the settings and size ratchets
status: Done
labels:
- research-radar
- follow-up
dependencies:
- TASK-17731
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Radar reads its settings from the environment in nine modules instead of a typed section in core/config_sections, and it grew four large functions past their ceilings: iter_content_router_specs, add_media_orchestrate, process_document_like_item and run_watchlist_job. Both ratchets were already red on dev and do not block merges there, but main enforces them.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Radar, OpenAlex key and Firecrawl key settings are read through core/config_sections, and test_env_read_ratchet.py reports nothing from Radar
- [x] #2 test_function_size_ratchet.py reports none of the four functions, without raising a ceiling
- [x] #3 Radar default, key and card configuration tests still pass
- [x] #4 test_endpoint_monkeypatch_ratchet.py reports nothing for research_radar.py
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This follows the existing config_sections pattern.
Sizes: iter_content_router_specs 854 of 860, add_media_orchestrate 798 of 800, process_document_like_item 761 of 762 lines and 16 of 18 parameters, run_watchlist_job 1153 of 1156 lines and 6 of 6 parameters.
Radar runs through run_radar_job instead of a branch in the feed pipeline. process_document_like_item takes DocumentDownloadOptions whole. A new test covers its visual-analysis opt-out, which had none.
The ratchet files still fail for entries that come from dev, none of them Radar's.
Every Radar switch now reads the same values: 1, true, yes, y, on and enabled, in any case and with spaces around them. The citation, ranking and trends switches used to accept fewer. RESEARCH_RADAR_CARDS_PER_DAY also allows spaces around the number. This ships in the same PR as Radar itself, so no installed server changes.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Radar, OpenAlex and Firecrawl settings are read through core/config_sections/research_radar.py. The four large functions are back under their ceilings without raising any, and the endpoint monkeypatch ratchet reports nothing for Radar.
Verification: all Radar suites 540 passed, including the PostgreSQL store; Research, scheduler and Workflows 2,948 passed; other Watchlists 1,259 passed with 4 failures that also fail on clean dev (test_legacy_for_user_still_initializes_storage, test_output_with_broken_template and two in test_opml_complete_export); ingestion and Collections 954 passed with 2 failures under machine load that pass when run alone. Bandit and the blocking static suite pass.
Known: the env-read, size and monkeypatch ratchets still fail on entries that come from dev, so main stays blocked by those until they are fixed separately.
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
