# Voice and campaign tools

TASK-16928.17–.22 extend the [adventure tools](RPG_Adventure_Tools.md). The owner can play entirely in text. Audio capture, illustration, narration and NPC generation start only after an explicit action. Use the signed-in server and its allowed models. Keep source review, error recovery and stop controls close to the action. Changing accounts or sessions must invalidate pending work.

## 17. Voice play

Hold to talk in the linked character chat. Show the transcript for correction before it can be sent. Support keyboard operation, cancellation during capture or recognition, explicit playback of visible narration and an optional NPC voice. Stop speech on demand. Speech failures leave the text intact. Do not store microphone recordings or include unrelated prompt data in speech requests.

Choose Voice to opt in. Hold the microphone button, Space or Enter, then release. Discard locally or explicitly transcribe through `/audio/transcriptions/ephemeral`. The server applies its normal limits and moderation and removes the temporary audio. An older server without this route cannot transcribe the clip. The UI never retries it on a route that permits retention. External speech providers may have separate data policies. Edit the transcript and insert it into the draft before sending. Playback reads the latest visible reply. The local compatibility check used Kokoro ONNX with Heart and Michael at 24 kHz and offline Whisper tiny.en on synthetic samples. It did not require a live microphone.

## 18. Inventory

Add validated owner commands to existing session history. Keep stable item identifiers and preserve existing starter gear. Transfers move a single stack or split it into a new stack. An actor can have one item per equipment slot. An equipped modifier affects a matching sheet check while equipped. Consumables restore a compatible resource up to its maximum. Reject invalid quantities, foreign owners, duplicate identifiers and invalid slots or effects before commit. Replay and branch the result through the existing snapshot.

Use the inventory panel for a character with a sheet. The owner records `inventory.acquired`, `inventory.equipped`, `inventory.unequipped`, `inventory.transferred` and `inventory.consumed` through the versioned event API. Use hand or charm slots, plus body in the two d20 systems. Each equipped bonus adds 1–3 to matching checks and attacks. Fate caps the result modifier at 12 and roll-under custom games subtract the bonus. A consumable restores 1–100 points to a compatible pool. A full pool does not spend the item. Transfer a single stack of up to 9,999 units or split it with a fresh ID. Empty stacks reserve their identity. Older descriptive gear remains replayable without executing arbitrary metadata. Only the reducer populates the separate `managed_items` map. Missing entries identify legacy rows even if their free-form fields resemble an effect. Look up historic IDs verbatim and require canonical new IDs.

## 19. Illustrated memories

Build a text card first from a disclosed scene or reviewed milestone. Preview the exact source and proposed illustration prompt. Require the owner to choose an available image backend and approve generation. Allow one request per confirmation. Provide a downloadable keepsake. A canceled or unavailable provider leaves a usable text card.

Select a table-visible scene from the adventure library or choose **Allow cards and exports** on a reviewed journal milestone. The latter stores an explicit `publication` decision through the existing owner-only journal event. An omitted decision on the next revision withdraws consent. A milestone decision does not make other journal entries visible. Review the text and source before generating art. The configured backend receives the displayed illustration prompt only. Generation can incur a charge even when canceled. A canceled generation never retries automatically. Refresh before retrying if the session changes.

## 20. Campaign editions

Let the owner select and preview a range of committed history. Use an allowlist and current disclosure checks. Include event and source attribution. Omit private notes, raw chat, undiscovered data and internal payloads. Offer readable journal and book downloads, a structured archive, and a narrated recording. A canceled or failed audio export leaves the selection available for retry. Local copies already saved by the user cannot be recalled.

Choose an inclusive range of session events. Each scene or approved milestone appears at its most recent release in this session. A later replacement, withdrawal or new release can remove it from an earlier range. Inherited milestones retain the original session attribution. Open that session to export its events. The journal places citations before the text, the book puts them after each chapter, and the JSON archive contains only the previewed entries. The WAV edition reads chapter titles and text, with attribution in the preview.

Narration uses one authenticated speech request per entry. The browser combines audio locally and stops after 64 MiB of downloaded chapter audio to bound the memory used for decoding. Choose a shorter range for larger recordings. An interrupted export keeps the selection. Requests already sent may incur costs.

## 21. NPC decisions

Give a discovered NPC bounded goals, memories and a voice. Send only permitted facts and the owner's explicit direction to a selected model. Accept a bounded set of structured intentions, enforce actor scope and request limits, and require a separate GM review before any proposed change can affect history. Invalid replies and stale state must fail safely.

Save an owner's `npc.configured` profile with one to three permitted actions (speak, act or wait), a goal, a speaking style, up to 700 characters of approved memory and 64–512 output tokens. Generation is a single non-streaming call. Only the selected name, explicit profile fields and direction enter this request. The WebUI sets `isolated_prompt: true` on an unsaved chat completion. The server limits this mode to explicit text and one model, excluding character guidance, account skills and provider fallback. There is no tool call, linked history or automatic retry. The account's provider controls still apply.

A reviewed draft is submitted alone as `npc.intent` and recorded as a model proposal even when auto-commit is enabled. Only the GM approval path applies the bounded statement or attempted action. The saved profile is outside the linked GM context. An approved intent survives profile edits and is visible to the GM while the contact is disclosed. Accepting it gives the NPC no authority to update other actors, spend resources or roll dice.

## 22. Model and usage controls

Keep campaign choices separate from account defaults. Identify the models used for narration, extraction, illustration and audio. Count actual requests with explicit units and optional spending controls. Keep provider authorization and pricing on the existing services. Distinguish estimated spending from billed cost. Leave budgets disabled by default and keep non-generating actions available at the limit.

Store model defaults, a lifetime allowance in US cents and four owner-entered per-request estimates under the existing owner-only campaign settings. Narration follows the linked chat's saved selection. Extraction covers structured NPC decisions. Imagery covers approved cards. Voice includes transcription, spoken replies and each narrated export chapter. Explicit per-use selections override defaults. Blank transcription delegates to the audio service.

The RPG workspace reserves before sending. A reservation uses the campaign version and a unique receipt key. The server computes the charge from the current configuration in the same transaction as the counters. Replays do not spend again. Changes to rates affect future reservations only. A stale version or an over-budget request stops dispatch. A zero rate costs nothing even after the allowance is exhausted. An interrupted request may count once reserved. These estimates cannot reconcile provider invoices or enforce limits outside the workspace. Existing provider admission and billing remain authoritative.

## ADR assessment

Use [ADR 011](../ADR/011-audio-api-semantics.md), [047](../ADR/047-per-user-audio-preset-ownership.md) and [309](../ADR/309-browser-tts-selection-ownership.md) for authenticated audio and account boundaries. [ADR 345](../ADR/345-rpg-session-continuation.md), [346](../ADR/346-rpg-roleplay-link.md), [347](../ADR/347-rpg-explicit-party-projection.md) and [348](../ADR/348-rpg-historical-branches.md) govern persistence, explicit chat context and disclosure. No change to the existing account-level admission or quota rules. [ADR 064](../ADR/064-usage-quotas-per-user-limits.md), [067](../ADR/067-llm-calls-accounted-in-provider-base-class.md) and [083](../ADR/083-llm-quotas-skip-calls-on-the-users-own-key.md) continue to govern usage accounting. No new ADR is needed for a workspace estimate stored in existing versioned campaign settings.

## Verification

Test real reducers and API transactions, including rejection and exact replay. Exercise WebUI controls with deterministic provider responses and cancellation, and check local speech paths without recording anyone. Run the RPG suites and compare static diagnostics with the parent.
