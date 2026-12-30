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
Addressed all Opus /requesting-code-review findings (1 Critical, 6 Important, 13 Minor): rejected run_immediately=True on AB test create with HTTP 422 before DB/audit writes (reverting OpenAPI status enum change and media_db dep), corrected NEXT_PUBLIC_X_API_KEY wording in README/.env.example, kept active SERPER_API_KEY in .env.example, fixed offline guide Ollama URL to /v1, preserved DuckDuckGo page-1 results on page 2+ errors and propagated NetworkError status_code, guarded ingest_web_content chunking with try/except, documented all 5 maintenance scheduler env vars in Docs/Published/Env_Vars.md, removed duplicate TTS metrics in tts_service_v2.py, wired ingestion scheduler shutdown callback, narrowed batch aggregate_metrics to score metrics, fixed reset_seconds=0 clamping and RateLimitsWidget epoch formatting, sanitized ChromaDB error log, hardened Dockerfile.worker healthcheck, and moved Sync last_known_cursor validation into Pydantic.
Neon review fixes (PR #6080): kept batch_evaluate, MetricsRegistry._register_standard_metrics (extracted _register_notes_graph_metrics), and run_audio_jobs_worker under function-size ceilings; moved STREAMING_MAX_RESPONSE_SIZE_* resolution to core/config_sections/chat.py and new maintenance scheduler env checks to core/config_sections/jobs.py; replaced endpoint monkeypatches on evaluations_embeddings_abtest and reprocess with home-module patches; moved Env_Vars.md edits to Docs/Operations/Env_Vars.md, documented STREAMING_MAX_RESPONSE_SIZE_BYTES/MB, tightened env_vars_undocumented_baseline.txt, and refreshed touched Docs/Published files; offloaded improved_chunking_process via asyncio.to_thread, fixed media_files_cleanup_service live env/interval/task tracking, bounded RateLimitsWidget Date epoch, enforced strict ASCII digit + non-conflicting last_known_cursor in SyncPushRequest, and deduped per-item aggregate metric keys.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Remediated net-new search HTTP, rate-limit, Chat dictionary token budget, lifespan wiring, MCP modules, config/schema, metrics/logging, .env.example Bedrock, and docs/Docker alignment issues off origin/dev (skipping PubMed on dev and PR #5534/#5686), plus all Opus code review findings. Verified with -p no:randomly: 40/40 new wiring/contract tests, 390/390 across Services/Evaluations/Web_Scraping/TTS/Media/Sync suites, guard=0, ruff=0 new, mypy=0 new, Bandit=0 findings.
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
