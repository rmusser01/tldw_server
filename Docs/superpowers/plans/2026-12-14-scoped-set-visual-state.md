# Scoped set_visual_state implementation plan

> **For agentic workers** Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan one checkbox at a time.

**Goal** — Allow an eligible provider to request an approved expression for the current character turn. Keep the text directive path for providers or surfaces that cannot negotiate the tool.

**Status** — Implemented in TASK-16459 following TASK-16449. The server setting and per-view permission are separate. Opting in routes eligible new Playground messages through native Chat. Saved Roleplay keeps text directives. ADR required: yes. [ADR-333](../../ADR/333-visual-state-tool.md) defines provider visibility, admission and stream events.

The steps below preserve the original plan. See the [browser regression guide](../../Code_Documentation/Buddy_Legacy_Emote_Recovery.md#browser-regression) for repeatable checks with a synthetic owner, reviewed fixture artwork and a deterministic provider. Mounted tests cover changes of owner and host. Live provider qualification remains outside this run.

**Architecture** — FastAPI and Pydantic for admission, a server-owned provider definition, an ephemeral event on the existing native Chat stream and a TypeScript adapter into `beginCharacterVisualTurn`. Start with one owned native streamed character turn. Saved Roleplay stays on text until a separate non-streaming delivery design proves freshness. Keep [the existing design](../specs/2026-12-12-shared-character-emote-buddy-states-design.md) as the behavioral contract.

## 1. Decide the authority and wire contract

- **ADR required before implementation.** Draft a decision and update `Docs/ADR/README.md`. Cover provider visibility of state names, explicit surface permission, reserved tool name, schema limits, capability negotiation, accounting, tool-result handling and rollback. Preserve [ADR-049](../../ADR/049-chat-history-selection-ownership.md) and [ADR-075](../../ADR/075-native-messages-and-mcp-tools-use-the-provider-recorder.md). Treat [ADR-121](../../ADR/121-workspace-tool-profile-admission.md) as proposed. The [unmounted conversation filter](../../Design/2026-12-10-conversation-tool-admission.md) supplies no grants.
- Trace `tldw_Server_API/app/core/Chat/completion_admission.py`, `completion_pipeline.py`, `tool_execution_service.py` and `tool_auto_exec.py`. Identify the final provider request and the last point before generic tool dispatch. Pin the authenticated actor resolution, per-turn opportunity to advertise and admission check for a returned call. If a supported provider requires a tool result or continuation, specify its bounded handling and recording before enabling it. Default to text for unsupported provider contracts.
- Propose an opt-in, per-attempt capability from the current client. Include only validated, explicitly shareable custom IDs with exact usable mappings. Bound the count and encoded size in the ADR. The server intersects the offer with verified owner, actor, surface, policy and provider support. The client remains authoritative for current local rendering. Keep credentials, asset paths, pack contents, target IDs and host revisions out of model arguments. Deny conflicting user tools named `set_visual_state`.
- Agree on a server acknowledgment of exactly one presentation mode before the first delta. Unsupported or empty offers start in text mode. Once tool mode is accepted, a missing, malformed or rejected call leaves live presentation at base or manual selection. Never switch transports mid-turn. Require an approved ADR and negative fixtures before proceeding.

## 2. Define and test the server rule

- Create `tldw_Server_API/tests/Chat/unit/test_visual_state_tool.py`. Fail first on an eligible offer and on disallowed actor, unverified owner, workspace denial, no surface permission, reserved state, empty intersection and provider incompatibility. Confirm an ordinary chat sends exactly its existing provider request.
- Implement a pure admission helper in `tldw_Server_API/app/core/Chat/visual_state_tool.py`. For an accepted example with two state IDs, the provider-facing function must have this shape.

```json
{
  "name": "set_visual_state",
  "parameters": {
    "type": "object",
    "properties": {"state": {"type": "string", "enum": ["curious", "joyful"]}},
    "required": ["state"],
    "additionalProperties": false
  }
}
```

- Accept one complete, strictly typed argument object. Reject missing, extra or duplicate keys, unknown IDs and malformed or oversized fragments. Recheck the same admitted owner, attempt, actor, policy and allowed set on receipt. Deduplicate by attempt and provider call ID. Reject a changed payload for an existing ID. Count each unique admitted event once against the five-event budget. Keep the final eligible candidate per host.
- Run `python -m pytest -q tldw_Server_API/tests/Chat/unit/test_visual_state_tool.py`. Check that the sixth call, a retry and a stale attempt cannot emit an extra event. Commit the helper and tests.

## 3. Exercise the stream and persistence boundary

- Add `tldw_Server_API/tests/Chat_NEW/integration/test_visual_state_tool_stream.py`. Use a deterministic provider with fragmented arguments, duplicate call IDs, an ordinary sibling tool and a text directive in the same answer. Verify the admitted visual call cannot execute an MCP command, change a Live status, consume another tool's approval or create a second user turn.
- Wire the approved offer at completion admission and emit a typed event from `tldw_Server_API/app/core/Chat/streaming_pipeline.py` only after complete call validation. Intercept the reserved name before ordinary dispatch. Preserve accounting, unrelated calls, Stop and clean terminal receipts. Persist the original cleaned answer and legacy emote metadata through `persistence_service.py`. Keep playback permission out of history, logs, copied metadata and replay receipts.
- Test cancellation, partial completion, timeout, reconnect and a strict fork. Require zero playback on recovered results. Verify old clients receive the existing protocol. Regenerate API types and fingerprint using the repository's CI versions if the public schema changes. Commit only the intended protocol delta after these checks pass.

```sh
python -m pytest -q tldw_Server_API/tests/Chat_NEW/integration/test_visual_state_tool_stream.py \
  tldw_Server_API/tests/Chat_NEW/integration/test_server_settled_generation_metadata.py \
  tldw_Server_API/tests/Chat/unit/test_native_forks_h2_api.py
```

## 4. Integrate the active client

- Under `apps/packages/ui/src` extend `services/__tests__/character-visual-state.test.ts` and `hooks/chat/__tests__/native-history-character-send.scene.test.tsx`. First run a conflict case where text requests `joyful` and a valid tool requests `curious`. Only `curious` may affect live presentation. A missing call must never release `joyful` during that turn.
- In `services/character-visual-state.ts` snapshot each eligible subscription at admission. In `hooks/chat/native-history-character-send.ts` keep `character-emote-stream.ts` cleaning and recording text in both modes. Gate live mood assignment for both `components/Common/Playground/Message.tsx` and the Visual Identity stage. Tool candidates need their own admitted event evidence in `hooks/chat/character-visual-settlement.ts` because stored directives may legitimately disagree. Preserve checks for the current owner, message, parent, selected view, saved answer and successful terminal receipt.
- On settlement restore the existing portrait history and manual precedence. Release only to a still-bound Buddy with exact artwork, within the existing one-second idle wait and two-second display limit. Reject changed account, character, host, pack or conversation, including a source card substituted for its fork. No prompt or history data should acquire authority to replay a cue.
- Run the following from `apps/packages/ui` and commit the client changes when green.

```sh
bunx vitest run src/services/__tests__/character-visual-state.test.ts \
  src/hooks/chat/__tests__/native-history-character-send.scene.test.tsx \
  src/hooks/chat/__tests__/roleplay-resume-send.test.ts \
  src/components/Common/PersonaBuddy/__tests__/IndependentBuddyHost.emotes.test.tsx
```

## 5. Qualify and release

- Add a native streaming fixture alongside the saved Roleplay control in `tldw_Server_API/tests/Chat/buddy_emote_browser.py`. Extend `apps/extension/tests/e2e/buddy-emotes.spec.ts` for WebUI and Options. Test mixed directives, no call, duplicate call, stale host, reduced motion and a provider without tools. Run the [browser regression](../../Code_Documentation/Buddy_Legacy_Emote_Recovery.md#browser-regression). Check provider request shape and call count independently of UI output.
- Require focused Python, client and browser tests, Bandit, typecheck, schema checks and permission review before opt-in rollout. Document provider support and which names leave the client. To roll back, stop offering the capability for new turns and let active turns finish in their negotiated mode. Confirm text-only behavior without rewriting history.
