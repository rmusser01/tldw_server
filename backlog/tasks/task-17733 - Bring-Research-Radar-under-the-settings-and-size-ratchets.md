---
id: TASK-17733
title: Bring Research Radar under the settings and size ratchets
status: To Do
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
- [ ] #1 Radar, OpenAlex key and Firecrawl key settings are read through core/config_sections, and test_env_read_ratchet.py reports nothing from Radar
- [ ] #2 test_function_size_ratchet.py reports none of the four functions, without raising a ceiling
- [ ] #3 Radar default, key and card configuration tests still pass
- [ ] #4 test_endpoint_monkeypatch_ratchet.py reports nothing for research_radar.py
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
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
