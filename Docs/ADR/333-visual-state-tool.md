# ADR-333 — Negotiate a scoped visual tool for native character streams

**Status:** Accepted
**Date:** 2026-12-15
**Decision owner:** TASK-16459 implementation session
**Related task:** TASK-16459
**Related spec/plan:** [Tool plan](https://github.com/rmusser01/tldw_server/blob/dev/Docs/superpowers/plans/2026-12-14-scoped-set-visual-state.md)

## Decision

Use a server-defined, presentation-only function on opted-in native character streams. The operator must explicitly enable support. Require a separate informed user choice on the current surface before offering exact custom expression IDs to the current provider. Send no credentials, asset addresses, target identity or host revisions in model arguments. Disable by default. The operator enables it with `TLDW_VISUAL_STATE_TOOL_ENABLED=true`. Limit the initial rollout to supported GPT-4o and GPT-4.1 variants at the official OpenAI Chat Completions endpoint. Custom endpoints remain in text mode.

Personal saved Roleplay has a non-streaming contract. Keep that default. An explicit Playground checkbox with the selected model and exact state preview routes new eligible messages through native Chat for this view. Explain the change in prompt, model and provider to the user. Revoke on a changed model, view or approved names. The client sends its offer to the authenticated server before it learns whether the server enabled the tool. A declined offer keeps native text handling for that turn.

## Context

Only admitted native turns have the saved input, authenticated actor and terminal result required for fresh settlement. The existing directive parser still cleans text and records legacy portrait history. Preserve [ADR-049](049-chat-history-selection-ownership.md), [ADR-067](067-llm-calls-accounted-in-provider-base-class.md) and [ADR-075](075-native-messages-and-mcp-tools-use-the-provider-recorder.md). Proposed workspace controls confer no permission. Workspace requests remain on text.

## Contract

The optional X-Tldw-Visual-Offer header contains an ASCII JSON object with version 1, attempt_id (fresh UUID), surface "playground" and states (1–16 distinct exact IDs). Cap the offer at 2048 bytes. Bind it to an admitted personal character turn and its owner on the server. Accept only the supported OpenAI streaming provider with function calling and no required continuation. Decline incompatible requests, conflicting user tools, stale scope, unsupported provider choices, retries and unverified actors. Keep the existing request and response for ordinary clients.

Before content, acknowledge a valid offer in a dedicated SSE JSON object with tldw_visual_mode_v1 containing attempt_id and mode "tool" or "text". Absence before content means text for old servers. Never switch later. In tool mode advertise set_visual_state with a single required string state from the admitted enum and no additional properties. Treat complete calls as terminal decorations on a response with normal assistant content. No extra generation, tool result, MCP permission, approval or continuation. Keep unrelated tools and normal provider accounting intact. Reserve the name before generic execution. Bound fragmented data, reject invalid, duplicate-key or oversized arguments, deduplicate by call ID and admit at most five events. Strip untrusted provider imitations of the two server fields. Emit tldw_visual_state_v1 containing attempt_id, call_id and state only for a validated event. Never grant playback from history, reasoning, diagnostics or a retried receipt.

## Alternatives considered

Always publishing pack state names would disclose user-authored information. A generic MCP function would give a decorative event an execution lifecycle. A second model call could change the answer and cost.

## Consequences

Tool mode suppresses live text cues even with no call. Only a still-bound host can consume the final eligible cue on clean, fresh settlement. The ordinary saved portrait and manual choices retain precedence after settlement. Disable new negotiations to roll back. Active attempts finish in their original mode.
