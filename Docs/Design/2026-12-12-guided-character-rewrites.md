# Guided character rewrites

TASK-16180.10 adds a reviewed alternative to a saved character reply or opening. A player can ask for a change such as “Keep the warning, but make the captain reluctant.” The original branch, including later turns, remains available. Editing the message in place would change the meaning of descendants. Generating directly into a saved branch would store drafts even when dismissed.

## Interaction

Choose **Guided rewrite** on a settled text response in a personal tracked character chat. Show the original, a short direction and the model that will see them. Request one non-streaming draft with the captured account and model. Send only the original text and the direction as data, with a fixed editing instruction. Exclude later turns, the composer draft, account secrets, tools and the saved conversation ID. Previewing creates no transcript entry. Changing the direction invalidates the preview. Cancel abandons the preview, including late results. Remove model reasoning from the source and the draft. Display both versions before an explicit **Save and use alternative**. Preserve raw greeting placeholders and avoid publishing a direction as dialogue.

## Persistence and recovery

Send only the reviewed text, one stable UUID and the captured selection to a scoped assistant alternative endpoint. Derive the parent from the selected source in a transaction under the conversation lock. A root opening gets another root. Existing response arrows return to the original and its descendants. Reuse the guarded result-follow action only after an acknowledgement. A stale target must never select another conversation. A lost acknowledgement allows an exact retry with the same ID, confirmed before the selection check so that later changes to the chat cannot hide a completed save. A definite refusal is final and says why. The new row copies only who spoke, never the mood or generation details of the original. Refuse ambiguous legacy projections, unsupported media, tools, workspaces, Sync v2 and document targets. The fork capability response reports `character_alternatives` so the action is hidden while Sync v2 is active.

The saved role-play Resume check only continues from the newest stored message. After a save that is the alternative, so the dialog and the guide point to **New Branch** for continuing the original. No database migration. No card changes.

ADR required: no. [ADR-049](../ADR/049-chat-history-selection-ownership.md) governs authority and [ADR-138](../ADR/138-chat-horizon-4-native-fork-sync-v2-citations-roleplay-media-and-spec-voice.md) governs saved character context. The operation uses existing graph nodes and verified leases. Update API artifacts under ADR-069.
