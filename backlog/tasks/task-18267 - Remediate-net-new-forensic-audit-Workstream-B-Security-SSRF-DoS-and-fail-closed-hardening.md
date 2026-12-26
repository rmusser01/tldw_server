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
Remediate net-new P0/P1/P2 security, SSRF, DoS, and fail-closed findings off origin/dev (skipping open PR overlaps #5017/#4673/#4900/#5418/#5404/#5793/#5496/#6062/#5797): eliminate os.getenv secret_ref oracle and WORKFLOWS_DEFAULT_* credential exfiltration in Workflows webhook adapter, bound discord/slack webhook request bodies with HTTP 413, route rss_fetch through http_client.afetch, add Playwright route/WS egress guards in EnhancedWebScraper, block Azure IMDS 168.63.129.16 and special IPv6 in egress.py/ACP and bound DNS cache, fail closed in MCP write classifier, setup_acp.sh checksum check, PII redaction, and Scheduler leader election, disable XML entity expansion and isolate user regexes in transform.py/chat_dictionaries, remove ast.Pow in program_evaluator, allowlist WorktreeRunner env, bound remaining uploads/archives, enable Jinja2 autoescape in email_service, and add subprocess timeouts + red-first regression tests. ADR check: ADR required: no — defensive security hardening conforming to ADR-026/ADR-042/ADR-054.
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
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Remediated net-new security, SSRF, DoS, and fail-closed findings off origin/dev (skipping open-PR overlaps #5017/#4673/#4900/#5418/#5404/#5793/#5496/#6062/#5797/#5439): removed webhook os.getenv secret oracle and external default-auth exfiltration, bounded Discord/Slack/Watchlists/PromptStudio/Zip reads, routed rss_fetch via http_client.afetch, added Playwright route/WS egress guard, blocked Azure IMDS 168.63.129.16 and special IPv6 in egress.py/ACP, failed closed in MCP write classifier, setup_acp.sh, PII redaction, and Scheduler leader election, hardened XML/ReDoS/ast.Pow/WorktreeRunner/email_service/subprocess timeouts. Verified 18/18 new security tests, 504/504 existing tests, 0 new ruff/mypy/bandit findings.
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
