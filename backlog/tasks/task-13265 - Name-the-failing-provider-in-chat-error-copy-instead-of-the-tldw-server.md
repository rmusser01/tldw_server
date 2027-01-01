---
id: TASK-13265
title: Name the failing provider in chat error copy instead of the tldw server
status: Done
assignee: []
created_date: 2026-09-19 14:47
updated_date: 2026-09-19 14:47
labels:
- chat
- webui
- error-handling
- truthfulness
- ux-audit
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A provider connection refusal renders "Something went wrong while talking to your tldw server" and directs the user to inspect server health. Reproduced live against a stopped Ollama: the tldw server was healthy and returned a correct 502; the unreachable hop was the provider. The user is dispatched to debug the one component that was working. Provider 401, 403, 429 and 5xx responses all fall through to this generic branch, and one branch matches an Anthropic credential error string while pointing the user at tldw server settings.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A provider failure names the provider and, where known, its endpoint.
- [x] #2 The suggested next action targets the provider, not the local server.
- [x] #3 Provider auth, rate-limit and upstream-failure responses each map to their own message rather than the generic fallback.
- [x] #4 The Anthropic credential error string no longer routes to tldw server settings.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Verified the WebUI HTTP adapter, the ordinary streaming service and both chat history recovery paths. Provider credential, quota and availability errors retain the selected provider and get distinct recovery actions. An unqualified tldw 401, 403 or 429 does not identify a provider. An Anthropic authentication_error and its legacy bare invalid x-api-key response have targeted coverage. A provider error frame after the first token now interrupts the reply while preserving its text.
The authenticated provider catalog can publish a configured endpoint for local providers. Error bubbles and partial replies resolve the matching HTTP(S) origin against the current catalog generation. The saved chat carries only the provider identifier. The display excludes userinfo, paths, queries and fragments, and drops the old origin when the active catalog changes.
Verification on the fix branch: 613 shared UI tests in 17 suites and 39 WebUI API client tests passed. Both WebUI typechecks, scoped ESLint and the shared import-cycle ratchet passed. Bandit found no Python source in the frontend scope. The regression tests first reproduced generic server guidance and the lost SSE error.
ADR required: no. Docs/ADR/025-llm-provider-adapter-routing-and-overrides.md already governs provider selection. The UI consumes existing error and provider-catalog data, and never registers or contacts the displayed endpoint.
Verified the client against three actual FastAPI response bodies from TASK-13902. The shared chat transport showed provider-specific quota guidance for Groq and llama.cpp HTTP 429 responses. For a Groq stream that sent text before reaching its quota, the client kept the original answer text and surfaced the terminal provider error. The provider adapters were deterministic fixtures. All three endpoint cases and all three client cases passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Chat identifies a provider that rejects credentials, reaches its quota or stops responding. Partial answers remain visible with recovery guidance and, when the local provider catalog supplies one, its current endpoint origin.
<!-- SECTION:FINAL_SUMMARY:END -->
