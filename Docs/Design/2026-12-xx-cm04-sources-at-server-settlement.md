# CM-04 (3): Sources at server settlement

**For owner review, 2026-12-19.** TASK-16911, [Wave 12b-C](../Development/2026-11-12-ux-burndown/wave12b-12c-scope.md).
[Decision 45](../Development/2026-11-12-ux-burndown-plan.md) calls for this note, not implementation.
**Owner approval required before work:** should saved replies retain ordered source
labels, excerpts and site origins, even though a web link would reopen only the
site, not the exact page?

## Proposed contract

Extend [D7 section 6.4](2026-10-04-d7-conversation-model.md), which lists
sources for P8 local import only, to cover newly settled assistant replies.
No backfill or change to import. Sources describe what the client presented
for this answer. They prove neither model use nor permission to read Media.

Add optional `tldw_sources_v1` to `ChatCompletionRequest` in
[`chat_request_schemas.py`](../../tldw_Server_API/app/core/Chat/chat_request_schemas.py)
for saved, owner-validated native completions only. Store the same key in
`message_metadata.extra_json`. Omit it for no results. Allow only an object
with a `sources` array, in citation order, of these exact variants:

| Mode | Required fields besides `mode` | Optional |
| --- | --- | --- |
| `rag` | `mediaId` (positive JS-safe integer), `title`, `excerpt` | none |
| `web_search` | `title` | `excerpt`, `url` (site origin only); no `mediaId` |

Use the [durable result budgets](../../tldw_Server_API/app/core/Chat/history_selection_schemas.py)
as ceilings: 1..20 entries, title 1,000 UTF-8 bytes, URL 2,048 bytes,
excerpt 1,000 Unicode scalars and 4,000 bytes, 16,000 excerpt scalars total,
65,536 UTF-8 bytes for the canonical JSON value. Reject blank strings, nulls,
extra keys and overflows before admission (422, no echoed values). Never
silently truncate or reorder numbered sources.

## Write and reload

1. **B19.** Negotiate an opt-in `native_completion_v1.sources_supported`
   at capture. In [normalChatMode.ts](../../apps/packages/ui/src/hooks/chat-modes/normalChatMode.ts)
   permit web search only for supported sends; project `buildWebSearchSources`
   (`name`, `content`, `url`) without raw result metadata. Narrow the
   `unsupported_history_native_result_metadata` check in
   [chatModePipeline.ts](../../apps/packages/ui/src/hooks/chat-modes/chatModePipeline.ts)
   only when the prepared request can carry the validated field. Keep refusal
   on older servers and for unrelated dynamic UI. Native completion currently
   selects normal mode; do not switch RAG prompts to that path just to save sources.
2. **B5.** Keep the validated projection on the request, outside provider
   arguments. In [completion_preparation.py](../../tldw_Server_API/app/core/Chat/completion_preparation.py),
   `state.completion_save_message` points to `_completion_save_message_with_continuation`.
   Merge the field into `prepared["extra_metadata"]` beside `assistant_generation_extra`
   for the answer only (streamed or not, including a saved partial), never
   system, input, intermediate tool calls or tool results. Do this **before**
   [`settle_history_admission` or `settle_selected_existing_input`](../../tldw_Server_API/app/core/DB_Management/chacha/message_store.py)
   so replay checks and the transaction cover both text and sources. No second
   write. Keep the five [generation keys](../../tldw_Server_API/app/core/Utils/generation_metadata.py)
   separate: they are shared with import and recovery. Selected durable turns
   already bind RAG-only `tldw_turn.result_v1` to `history_result_v1`; reject
   a second source field there. Leave document citations unchanged.
3. **B18.** [MessageCreate](../../tldw_Server_API/app/api/v1/schemas/chat_session_schemas.py)
   retains only `workspace_rag_sources_v1` in `metadata_extra` (Knowledge
   sources require Media IDs; 1..64, 262,144 encoded characters).
   [send_message](../../tldw_Server_API/app/api/v1/endpoints/character_messages.py)
   restricts it to unsynced workspace assistant messages. Native completions
   bypass this route. For client-settled fallback, allow **only the new key**
   under the same negotiated contract on versioned assistant settlements,
   including global and Sync owners. Narrow the matching
   [chat-helper guard](../../apps/packages/ui/src/hooks/chat-helper/index.ts)
   together with the server check. Keep the workspace key's restrictions;
   reject mixed formats and arbitrary metadata.
4. Restore display sources from selected `extra_metadata` in
   [formatSelectedHistory](../../apps/packages/ui/src/db/dexie/helpers.ts) and
   from `metadata_extra` in [useServerChatLoader](../../apps/packages/ui/src/hooks/chat/useServerChatLoader.ts).
   Preserve legacy readers. Never inject these fields into later model context.

## Privacy and Sync

Project absolute HTTP(S) URLs to origins **before sending**. Reject credentials
and non-origin URLs on the server. Paths, queries and fragments can contain
secrets; never use the raw URL as a fallback title. Use the origin or "Source".
Even hosts and excerpts reveal interests to chat readers. Treat them as chat
content: no logging, automatic fetching or new sharing rights.

Under decision 34, [`message_sync_payload`](../../tldw_Server_API/app/core/Sync/v2/chat_payloads.py)
aliases [`chat_first_link.message_payload`](../../tldw_Server_API/app/core/Sync/v2/chat_first_link.py).
It publishes stored text, not message metadata. Sync devices get no source
list; URLs already in answer text still travel. No outbox or tombstone change.

**Acceptance checks after approval:** reload both variants with and without
streaming; verify identical replay and changed-source conflict for the same
reply ID, rejection at cap + 1, old-server refusal, and absence of metadata
from provider requests and device pulls.

**ADR required: no** for this review note. [ADR-049](../ADR/049-chat-history-selection-ownership.md),
[ADR-034](../ADR/034-durable-server-origin-sync-mutation-batches.md) and
[ADR-312](../ADR/312-converge-native-notes-chat-sync-histories.md) continue
to govern selection, publication and access. If approved, record the new
public field and retention rule in a new ADR before implementation.
