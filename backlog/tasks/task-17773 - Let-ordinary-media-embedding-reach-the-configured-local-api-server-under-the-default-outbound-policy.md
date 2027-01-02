---
id: TASK-17773
title: Let ordinary media embedding reach the configured local_api server under the
  default outbound policy
status: Done
labels:
- embeddings
- security
- backend
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Ordinary media embedding with the local_api provider is refused by the default outbound policy when the operator's embedding server is on a private or loopback address. Existing problem, found during TASK-12020.45. Workspace indexing already allows exactly the server-configured URL under ADR-030.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 With default settings, embedding a media item through the configured private or loopback local_api URL succeeds
- [x] #2 Any other private address, a user-supplied URL, and a redirect away from the configured endpoint are still refused
- [x] #3 No broad private-address override is needed or introduced
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR check: ADR required: no. ADR path: Docs/ADR/030-configured-local-llm-egress-policy.md. This applies the accepted scoped-origin rule to one more configured-local caller and changes no rule.
Reproduced on origin/dev f68165824d8 with no egress variables set: the call was refused (port_not_allowed) and the stub got no request. Both local_api calls in Embeddings_Create.py now pass provider_resolution.configured_local_embedding_scope, which reads the server settings on every call and returns a scope only when the call's URL equals embedding_api_url and embedding_provider is local_api.
Verification: test_media_embedding_configured_egress.py 22 passed (8 failed before the fix); a real media item was embedded and stored in Chroma through a loopback stub. 192 related test files run. Failures that also occur at the base commit: test_engine_import_guard, test_forked_child_exits_in_under_2_seconds, test_evaluations_missing_action, test_concurrent_empty_and_valid_streams_keep_usage_accounting_isolated, test_timed_out_index_leaves_event_loop_and_cache_available. Three other timing failures under heavy machine load each passed when rerun. Bandit 0 findings; ruff, mypy, static lint suite, suppression guard, shard coverage and call-graph scan clean.
Review by a Claude Fable subagent (in place of the bot reviews, at the owner's direction): no critical findings, 2 important and 7 minor, all fixed. The provider name is matched the way the runtime matches it; an unusable embedding_api_url logs a warning without the URL; the helper imports config on use; the redirect, metadata and private-address tests are stricter; docs and changelog state that the configured URL can no longer be 0.0.0.0, link-local or metadata; the false LOCAL_API_URL override claim is gone from the docs. After those fixes: 31 tests in the new file, 348 across the suites closest to the change, and all ratchets pass.
Known limits: AsyncLocalAPIProvider has no scope; no production path reaches it.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Ordinary media embedding with local_api now reaches the operator's exact embedding_api_url on a loopback or private address under the default outbound policy (ADR-030). Other private addresses, caller-supplied URLs, caller config copies and cross-origin redirects are still refused, and the denylist and metadata rules still win.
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
