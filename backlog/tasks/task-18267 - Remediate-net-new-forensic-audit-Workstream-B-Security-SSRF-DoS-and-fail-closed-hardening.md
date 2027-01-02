---
id: TASK-18267
title: 'Remediate net-new forensic audit Workstream B: Security, SSRF, DoS, and fail-closed
  hardening'
status: Done
labels:
- audit
- security
- bugfix
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remediate net-new P0/P1/P2 security, SSRF, DoS, and fail-closed findings off origin/dev (skipping open PR overlaps #5017/#4673/#4900/#5418/#5404/#5793/#5496/#6062/#5797/#5439): eliminate os.getenv secret_ref oracle and WORKFLOWS_DEFAULT_* external credential exfiltration in Workflows webhook adapter, bound discord/slack/telegram webhook request bodies with HTTP 413, route rss_fetch through http_client.afetch, add Playwright route/redirect/SW/WS egress guards in EnhancedWebScraper, block Azure IMDS 168.63.129.16 and special IPv6 in egress.py/ACP and bound DNS cache with OrderedDict, fail closed in MCP write classification (base + security + protocol), setup_acp.sh checksum check, PII redaction, and Scheduler leader election (with self-healing TTL), harden XML/ReDoS (finditer_untrusted + off-loop chat_dictionaries), replace ProgramEvaluator eval with bounded numeric AST interpreter, tighten WorktreeRunner protected env keys, bound remaining uploads/archives, enable Jinja2 autoescape in email_service, and add configurable subprocess timeouts + red-first regression tests. ADR check: ADR required: no — defensive security hardening conforming to ADR-026/ADR-042/ADR-054.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Workflows webhook secret_ref env oracle and default credential exfiltration eliminated
- [x] #2 Discord/Slack webhooks and remaining upload/archive endpoints enforce bounded reads (HTTP 413)
- [x] #3 Playwright, rss_fetch, egress.py/ACP IPv4+IPv6, XML/ReDoS/ast.Pow/WorktreeRunner/email_service/timeouts hardened
- [x] #4 MCP write classifier, setup_acp.sh, PII redaction, and Scheduler leader election fail closed with red-first tests
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Addressed all Opus /requesting-code-review findings (1 Critical, 7 Important, 10 Minor): added finditer_untrusted to safe_regex.py and safe_regex_worker.py (fixing slicing and non-ASCII regressions), added service_workers=block + max_redirects=0 + Location/post-goto egress checks in Playwright scraper, failed closed in MCP tool_execution/security.py and protocol.py, self-healed corrupt leader acquired_at to now instead of permanent lockout, replaced ProgramEvaluator eval with bounded numeric AST interpreter blocking string-multiply/format DoS, offloaded chat_dictionaries conflict analysis with 2s wall-clock budget and timeout skipping, preserved 127.0.0.1:8000 default local origin in webhook.py and updated Virtual_Keys/Workflows_PRD docs, made DB_Backups timeout env-configurable with distinct TimeoutExpired reporting, allowed harmless XHTML DOCTYPE without entities, removed CGNAT block in ACP hardening and used OrderedDict DNS cache, and reused read_bounded_body in telegram_support.py.
Neon review fixes (PR #6078): routed all 11 new env vars through core/config_sections/{server,watchlists,database,workflows}.py and documented them in Docs/Operations/Env_Vars.md + Docs/Published/Env_Vars.md; extracted _install_playwright_egress_guards (with response disposal on fulfill failure and context cleanup on setup failure), hoisted _canonical_origin/_default_auth_origin_allowed in webhook.py (with cross-origin fallback auth stripping on redirects), and kept DockerRunner.start_run under ceiling; added threading.Lock around _DNS_RESOLUTION_CACHE, per-hop tenant egress re-check on RSS redirects, inline global flag + 4096-char pattern fullmatch support in chat_dictionaries._safe_search_entry_regex, and positive/finite zip limit validation; cleared all TQT flags and replaced endpoint monkeypatch on prompt_studio_test_cases with home-module patch.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Remediated net-new security, SSRF, DoS, and fail-closed findings off origin/dev plus all Opus code review findings. Verified with -p no:randomly: 20/20 new security tests, 78/78 egress, 222/222 safe_regex, 3/3 Playwright guard, 15/15 PG backup deadline, 110/110 workflow integration adapters, 207/207 text/webhook/chat_dictionaries, 144/144 MCP security/protocol, 162/162 Scheduler/Discord/Slack/Telegram, 13/13 program_evaluator, guard=0, ruff=0 new, mypy=0 new, Bandit=0 findings, bash -n setup_acp.sh passed.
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
