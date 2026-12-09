---
id: TASK-16129
title: Bump chat max tool calls default to 250 with adjustable cap and user setting
status: Done
labels:
- chat
- tools
- settings
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Raise the default per-turn chat tool auto-execution limit from 3 to 250, make the server ceiling configurable via chat_max_tool_calls_cap / CHAT_MAX_TOOL_CALLS_CAP (default 1000, up to 10000), add an optional per-request max_tool_calls override on ChatCompletionRequest stripped before upstream provider calls, and expose a user-adjustable maxToolCallsPerTurn setting in WebUI ChatSettings.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Default chat_max_tool_calls is 250 in chat_service.py and config.txt, with configurable CHAT_MAX_TOOL_CALLS_CAP (default 1000, bounds 1..10000)
- [x] #2 Keep get_chat_max_tool_calls() zero-arg compatible and add resolve_chat_max_tool_calls(requested) clamped to [1, cap]
- [x] #3 Add optional max_tool_calls on ChatCompletionRequest, strip from upstream provider payloads, and wire into both streaming and non-streaming tool auto-exec
- [x] #4 Add maxToolCallsPerTurn (default 250) in WebUI ChatSettings and forward max_tool_calls in both streaming and non-streaming TldwChat requests
- [x] #5 Document CHAT_MAX_TOOL_CALLS and CHAT_MAX_TOOL_CALLS_CAP in Docs/Operations/Env_Vars.md, pass env-vars ratchet lint, and pass backend + frontend tests
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR check: ADR required: no. Adjusts existing chat tool-call config bounds and exposes an optional per-request/UI parameter without changing architecture boundaries.
Renumbered from TASK-16074 to TASK-16129 after checking origin/dev and open PRs (overall max 16127).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Bumped default chat_max_tool_calls from 3 to 250, added configurable server ceiling chat_max_tool_calls_cap / CHAT_MAX_TOOL_CALLS_CAP (default 1000, bounds 1..10000), added zero-arg-compatible resolve_chat_max_tool_calls(requested), added optional per-request max_tool_calls stripped before upstream LLM calls via _chat_max_tool_calls across streaming and non-streaming execution, wired user-adjustable maxToolCallsPerTurn in WebUI ChatSettings through models/index.ts, ChatTldw, and TldwChat, and documented both env vars in Docs/Operations/Env_Vars.md. Verified: 133/133 Chat unit tests passed, 48/48 WebUI Vitest tests passed, Bandit 0 issues, env-var docs ratchet clean for CHAT_MAX_TOOL_CALLS and CHAT_MAX_TOOL_CALLS_CAP.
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
