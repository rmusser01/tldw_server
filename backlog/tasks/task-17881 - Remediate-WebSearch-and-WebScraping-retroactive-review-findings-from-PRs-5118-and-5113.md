---
id: TASK-17881
title: 'Remediate WebSearch and WebScraping retroactive review findings from PRs #5118
  and #5113'
status: Done
labels:
- backend
- web-scraping
- web-search
- retro-review
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Fix live Important findings from retroactive code reviews of PR #5118 (pass remaining report deadline as timeout to chat_api_call and summarize in _aggregate_results; avoid asyncio.to_thread for zero-I/O fallback preview construction in _generate_report) and PR #5113 (harden without_default_port and DomainFilter against userinfo@, empty ports, leading-zero default ports, and non-default ports bypassing blocked_domains; evaluate URLPatternFilter and KeywordRelevanceScorer against normalized crawl URLs and remove extension substrings from _EXCLUDES that defeat leaf-only filtering). ADR required: no (bugfixes and hardening inside existing Web_Scraping modules).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Pass remaining report deadline as timeout to chat_api_call and summarize and run zero-I/O fallback directly without asyncio.to_thread (#5118)
- [x] #2 Harden without_default_port, DomainFilter, and seed host handling against userinfo@, empty ports, and port suffixes (#5113)
- [x] #3 Evaluate crawl URLPatternFilter/KeywordRelevanceScorer cleanly without false drops from fragments/tracking params or extension substrings in _EXCLUDES (#5113)
- [x] #4 All Web_Scraping and WebSearch tests, ruff, mypy, suppression guard, and Bandit pass
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Addressed all pre-push review (aecfb4da) findings: canonical IPv6/port-scoped DomainFilter matching, without_default_port multi-colon/unbracketed IPv6 guard and leading-zero non-default port canonicalization, normalize_for_crawl & legacy filter cleanup, visit-phase normalized scoring in ProfileTraversalPolicy, shared cap_provider_app_config_timeout used by both Summarization_General_Lib and workflow._call_adapter_text (plus BYOK credentials cap and finite/non-bool timeout guard), and full regression tests (37/37 passed, ruff/mypy 0 new, guard PASS, Bandit 0 new).
PR #6018 review fixes: hoisted _build_chunk_infos out of _aggregate_results (keeping <=300 lines), added ProviderCallCredentials.with_app_config for BYOK timeout capping + regression test, normalized trailing dots in DomainFilter._normalize_host and guarded hostless port in without_default_port. Verified 35 tests passing, guard/ruff/TQT clean.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Remediated retroactive code review findings from PRs #5118 and #5113. #5118: forwarded remaining report deadline as timeout to summarize() (via Summarization_General_Lib.analyze/_summarize_via_adapter capping effective api_timeout) and chat_api_call(), avoided asyncio.to_thread for zero-I/O fallback preview construction in _generate_report, and handled same-tick completion/disconnect cleanly. #5113: hardened without_default_port and DomainFilter against userinfo@, empty ports, leading-zero default ports, IPv6 ports, and non-default ports bypassing blocked_domains; stripped userinfo@ from seed domain in ProfileTraversalPolicy; evaluated crawl filters/scorers against normalize_reference() output while preserving raw request URLs; and removed extension substrings from _EXCLUDES so ContentTypeFilter leaf-only logic is not defeated. ADR required: no (bugfixes and hardening inside existing Web_Scraping and Summarization modules). Verification: pytest WebSearch + Web_Scraping suites (64 passed), ruff diff-ratchet (8 files, 0 findings), mypy diff-ratchet (5 files, 0 new), suppression guard PASS, Bandit 0 new findings.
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
