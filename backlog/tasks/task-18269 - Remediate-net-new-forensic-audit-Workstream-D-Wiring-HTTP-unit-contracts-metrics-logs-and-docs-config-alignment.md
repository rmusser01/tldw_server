---
id: TASK-18269
title: 'Remediate net-new forensic audit Workstream D: Wiring, HTTP/unit contracts,
  metrics/logs, and docs/config alignment'
status: Done
labels:
- audit
- wiring
- docs
- bugfix
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remediate net-new P0/P1/P2 wiring, HTTP/unit contract, logging/metrics, and docs/config findings off origin/dev (skipping PubMed already fixed on origin/dev and open PR overlaps #5534/#5686): check non-2xx HTTP statuses in Brave/Searx/DuckDuckGo search providers, normalize X-RateLimit-Reset and clamp Retry-After>=1 in kanban_deps, use tokenizer in Chat/chat_dictionary, wire ingestion_sources_scheduler and media_files_cleanup_service into lifespan, add chats/characters to mcp_modules.yaml, fix config.txt key mismatches, wire run_immediately/force_regenerate_embeddings/aggregate_metrics/last_known_cursor, resolve tts_ttfb_seconds collision and register notes_graph_* metrics, backoff DigestKeyConfigError log storm, log swallowed error causes, fix main.py F821 annotations, and fix .env.example Bedrock misrouting plus README/Docker/Docs contradictions. ADR check: ADR required: no — bug fixes, wiring completion, and doc alignment.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Brave/Searx/DDG search providers surface non-2xx errors; X-RateLimit-Reset and Chat dictionary token budgets consistent
- [x] #2 Unwired services, MCP modules, config keys, ignored API params, aggregate_metrics, and metric registrations fixed
- [x] #3 Live log storms and opaque swallowed errors fixed; .env.example Bedrock misrouting and docs/Docker/config contradictions resolved
- [x] #4 Red-first regression tests passing with 0 new ruff/mypy/bandit findings
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Remediated net-new wiring, HTTP/unit contract, metric/log, and config/docs findings off origin/dev (skipping PubMed already fixed on dev and PR #5534/#5686): enforced non-2xx errors in Brave/Searx/DDG, normalized Evaluations X-RateLimit-Reset and clamped kanban Retry-After>=1, used tokenizer in Chat/chat_dictionary, wired ingestion_sources_scheduler and media_files_cleanup_service into lifespan, added chats/characters to mcp_modules.yaml, fixed config.txt typos and streaming_max_response_size_mb, wired run_immediately/force_regenerate_embeddings/aggregate_metrics/last_known_cursor/perform_chunking, unified tts_ttfb_seconds and registered notes_graph_* metrics, deduplicated DigestKeyConfigError storm, logged swallowed error causes, fixed main.py F821 annotations, fixed .env.example Bedrock OpenAI misrouting and README/Docker/Docs contradictions. Verified 30/30 new wiring/contract tests, 0 new ruff/mypy/bandit findings.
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
