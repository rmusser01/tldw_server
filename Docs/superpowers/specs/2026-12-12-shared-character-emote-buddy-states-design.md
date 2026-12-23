# Shared visual states for character emotes and Persona Buddy

Status: First slice implemented in TASK-16415, shell and provider support in TASK-16459
Date: 2026-12-12
Backlog: TASK-15084

## Behavior before implementation

The two character-chat hooks use [the same streaming parser](../../../apps/packages/ui/src/hooks/chat/character-emote-stream.ts). It removes standalone `Emote:` directives outside code fences, drops consecutive duplicate labels and emits up to five requests per response. The hooks store the cleaned text, final mood and event offsets. The [message portrait](../../../apps/packages/ui/src/components/Common/Playground/Message.tsx) prefers the resolved Visual Identity image, then the character mood image, then the base avatar. Explicit mood takes precedence over text inference.

Tracked character chats on WebUI and extension Options take the [native history sender](../../../apps/packages/ui/src/hooks/chat/native-history-character-send.ts). Today it streams ordinary Chat deltas and uses server settlement. It does not call the legacy client parser. Native Chat [saves the reply](../../../tldw_Server_API/app/core/Chat/streaming_pipeline.py) without the dedicated character endpoint's emote prompt and metadata processing. Saved private and global Roleplay turns can also use [the saved-roleplay sender](../../../apps/packages/ui/src/hooks/chat/roleplay-resume-send.ts). Its [non-streaming completion](../../../tldw_Server_API/app/api/v1/endpoints/character_chat_sessions.py) uses its saved prompt and currently commits reply text without emote processing.

The [Persona shell](../../../apps/packages/ui/src/components/Common/PersonaBuddy/BuddyShellHost.tsx) resolves trusted Live status, authored pack triggers and the active reviewed pack. The [state resolver](../../../apps/packages/ui/src/components/Common/PersonaBuddy/personaVisualState.ts) can give a runtime override precedence over tool or voice status. The [companion engine](../../../apps/packages/ui/src/components/Common/PersonaBuddy/personaCompanionEngine.ts) treats its existing leases as competing semantic states and can cancel an active action when acquiring a lease.

The [independent Buddy host](../../../apps/packages/ui/src/components/Common/PersonaBuddy/IndependentBuddyHost.tsx) owns the existing conversation attachment. It presents the versioned Buddy raster profile and suppresses the Persona shell when attached. Its [interaction controller](../../../apps/packages/ui/src/components/Common/PersonaBuddy/BuddyInteraction.tsx) reports thinking during the main chat stream, including with its panel closed.

## Decision

Share a small frontend request for a visual state. Keep each host responsible for its artwork, fallback and timing. Character streams request expressions on their active portrait. The first Buddy consumer is the independent host with a current conversation attachment. Check the attachment's exact conversation and assistant kind and ID against the admitted character turn. Workspace attachments and the Persona shell continue with their existing behavior. Evaluate a Persona shell adapter once it has a trusted character-conversation binding.

This preserves the current character behavior and lets Buddy expose decorative expressions while keeping its live status truthful. A single shared rendering engine would require moving portrait selection, pack playback and interaction scheduling together. A tool-first design would make expressions depend on model tool support and introduce provider and permission work before either client could share the local path.

## Request and lifecycle

The producer supplies the validated state label and the existing turn and event identity. Application code attaches the target captured at turn admission, including account and connection scope, conversation, actor, the exact mounted host or generation, and the attached Buddy profile revision where applicable. The renderer accepts a request only if these values still match its current binding. The label is the only value supplied by the model. The active host provides the accepted state IDs and resolves assets through its existing loader.

Retain one candidate per eligible host within the existing five-event turn budget. Use the attempt ID and per-attempt event ordinal to deduplicate delivery. The same state and text offset can recur after an intervening directive. The latest eligible event replaces the earlier candidate. Clear on Stop, turn replacement, unmount or a change in identity, binding or artwork revision. Terminal history keeps the existing portrait result and the existing emote metadata. Reading or replaying stored history emits no live request.

## State mapping

| Input | Character portrait | Persona Buddy |
| --- | --- | --- |
| `Emote: embarrassed` | Keep existing Visual Identity selection and mood image lookup. | Use the exact `embarrassed` mapping only if it is a valid custom state with an authored asset in the attached Buddy's versioned raster profile. |
| `Emote: sad smile` | Keep the parser output `sad-smile` and existing image resolution. | Match `sad-smile` literally. A pack that only has `sad_smile` supplies no match. |
| `Emote: speaking` or another built-in Buddy state | Continue handling the label as a character emote. | Reserve all Buddy built-in states for app signals. |
| A safe unknown label | Preserve the current final mood and event metadata. Use the existing image fallback. | Skip the request and render the current Buddy state. |

Use the existing emote normalizer at text ingress and the Persona Visual custom-state validator at the Buddy boundary. An exact state must have a usable mapping in the current presentation mode. Handling a missing state may use the existing visual fallback. Treat only an authored mapping for the requested state as a match. The character's separate `/emote` command keeps its current Visual Identity normalization and manual selection precedence.

The portrait updates during the admitted stream using the current presentation precedence. Retain only the last eligible Buddy candidate while the turn is active. Release it on successful settlement of that same turn, and play it when the attached host returns to idle within one second. Drop the candidate on a failed or stopped turn, a new turn, loss of foreground ownership or any other busy state. While visible, a Buddy expression lasts at most two seconds. Retire its rendered layer on expiry or preemption even if the replacement media is loading. Use the most recent valid base frame or the host's normal static placeholder during that gap. Reduced motion can use an exact authored static PNG when present. Otherwise keep the normal static presentation. Stale media results cannot restore an expired or replaced layer.

## Future model tool

Use `set_visual_state` if a later feature exposes this behavior as a tool. The name describes the visual result for character, Buddy and other approved client surfaces. Advertise only state IDs offered by the active host and accept a single `state` argument. The runtime binds the target and turn, checks the current user and surface permission, enforces the available states and then submits the same local presentation request.

Keep one presentation transport per turn. A turn that advertises the tool uses admitted tool events for shared presentation. The character parser still strips directives and retains their legacy metadata for settled history. In tool mode, suppress directive-driven live mood updates on both message portraits and the Visual Identity stage. When no tool call is admitted, keep each live surface's ordinary base or manual selection. At settlement, restore its existing history precedence and metadata. The client deduplicates tool retries by turn and call identity and uses the same bounded budget. Models without tool support keep the text directive route. Tool registration and provider admission are follow-up work.

## First implementation slice

1. Pin current legacy character behavior for whole and split-stream directives, fenced text, manual choice, fallback and saved metadata. Share the existing character emote instruction and parser with the native Chat path only after the server has resolved the owned character from native history. Keep ordinary Chat and other actors on their current paths. In the native stream, parse admitted assistant deltas before live display and feed the transient event to the scoped request. The server parses the authoritative reply before settlement and stores cleaned content and the existing `mood_label` and `emote_events` metadata. The same cleaning applies to a persisted partial. The client accepts the server's settlement without a second write. A Buddy cue requires clean terminal completion plus the still-current saved-message receipt. A receipt from an interrupted or failed stream alone never starts a cue. For saved Roleplay completions, reuse the character prompt and whole-response parser in the server-owned generation. Resolve the last admitted event from the fresh, still-current completion and exact stored message metadata. Release a cue only when the handler can distinguish a new successful completion from a returned receipt. Leave Buddy at its ordinary state when the response cannot establish freshness. Receipt recovery, restored history and failed or stopped turns emit no cue.
2. Connect the native turn producer to the independent Buddy through an in-memory subscriber in the same UI instance. Match the subscriber's exact owned attachment and revision for every event and settlement. Check missing and reserved states, the most recent cue, busy-to-idle timing, delayed raster loads, Stop, retry, account and route changes, and a new turn replacing an earlier pending cue.
3. Exercise native streaming and saved Roleplay completion through the mounted message portrait, Visual Identity stage and independent Buddy on WebUI and extension Options. Check one eligible conversation attachment and controls for an unrelated character, a workspace attachment and an unbound Persona shell. Prove that raw directives do not enter native saved content and that focus, position and normal Buddy output stay intact. Keep raster and video fallback tests on the existing Persona shell as compatibility controls.

## Implementation notes

TASK-16415 implements the text directive path. Native Chat streams the original deltas for local parsing. The server cleans complete and interrupted replies and stores UTF-16 offsets with the selected message. The client checks the terminal success signal, saved message, owner, input parent and event sequence before releasing a cue.

Saved Roleplay writes the emote metadata in the same transaction as the answer. A fresh saved response carries an explicit false value in the Idempotency-Replayed header. Replayed receipts carry true. An absent header leaves live playback disabled. The response body and recovery journal carry no reusable playback permission.

A fork uses its own conversation-bound snapshot address. The receipt’s historical source card cannot receive the fork’s cue. Regenerate and Continue keep the selected reply visible until settlement and clean character recovery text without playing a new reaction.

TASK-16449 adds a [browser regression and recovery guide](../../Code_Documentation/Buddy_Legacy_Emote_Recovery.md) for the versioned edit and strict fork behavior from TASK-16432. The browser test covers WebUI and extension Options against saved Roleplay with a deterministic provider.

## Optional reactions in TASK-16459

- The [Persona shell](../plans/2026-12-14-persona-shell-character-emotes.md) receives ephemeral reactions only after the owner links that Persona to the open character conversation. A fork requires its own link.
- The [provider tool](../plans/2026-12-14-scoped-set-visual-state.md) requires both server enablement and a separate user choice to share the displayed expression names. Eligible Playground messages then use native streaming. The active turn keeps its negotiated mode through settlement.

## ADR check

The original slice reused existing contracts. ADR required: yes for the follow-up. [ADR-334](../../ADR/334-persona-shell-links.md) governs the temporary link and [ADR-333](../../ADR/333-visual-state-tool.md) governs provider negotiation.

[ADR-049](../../ADR/049-chat-history-selection-ownership.md) governs native settlement, [ADR-046](../../ADR/046-persona-live-conversation-and-voice-runtime.md) governs Live, and [ADR-149](../../ADR/149-persona-video-packs-require-reviewed-raster-fallback.md) governs media fallback.
