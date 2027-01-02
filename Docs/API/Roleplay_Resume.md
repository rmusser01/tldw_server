# Resume a character conversation

Use authenticated `GET /api/v1/config/docs-info`. Check `capabilities.roleplay_resume_contract_version >= 1` and all four entries in `roleplay_resume_features` — `snapshot_completion`, `fenced_completion`, `idempotent_user_append`, and `nonstream_assistant_persist`. Keep using non-streaming completion unless `stream_assistant_persist` is also advertised. An OpenAPI route alone cannot establish support. Use the same authenticated owner and global conversation throughout. Active Sync and workspace Resume are unsupported.

1. Load the saved conversation's Resume state. Require an eligible snapshot and retain the entire original fence including snapshot digest, settings version, history version and tail ID/version. Missing or invalid snapshots require a new conversation. Never substitute the current library card.
2. POST a stable message ID, content and expected fence to `/api/v1/chats/{chat_id}/roleplay/messages`. Retain the returned ID, version and fence. An identical retry returns the original receipt. Conflicting ID reuse or drift returns 409 without appending.
3. POST `tldw_roleplay_resume_v1` to `/api/v1/chats/{chat_id}/complete-v2` with `version: 1`, `input_message_id`, `input_message_version`, a stable new `assistant_message_id` and `expected` set to the acknowledged fence. Omit message, model, prompt, sampling and other overrides. Saved behavior determines generation. Current authorization, limits, provider availability and prompt cost policy still apply.
4. By default read the JSON result. Use `saved`, the authoritative IDs and returned fence. If `saved` is false, retain the generated text locally and inspect `unsaved_reason`. Never silently resubmit against a newer tail.

A missing or invalid non-streaming acknowledgement triggers a read of the original operation under its owner and history lock. A confirmed matching receipt returns `saved: true` and `Idempotency-Replayed: true` without another provider call. If neither the commit nor the read can be verified, the server returns 503 with `persistence_unknown` and `saved: null`. Keep the original IDs for reconciliation. A confirmed rollback leaves the generated text available with `saved: false`.

## Optional stream

Set `stream` to true in step 3 and use an assistant ID without surrounding whitespace. Use a provider that reports a successful `finish_reason` of `stop`. A transport delimiter such as `[DONE]` alone cannot confirm that a reply finished. Providers without a supported finish signal can use non-streaming completion. The first SSE data event carries `tldw_roleplay_resume_v1` with the admitted generation. Display `choices[0].delta.content` as a draft. A complete stream ends with a server-issued `persist` object followed by `[DONE]`. Use its exact cleaned `assistant_content` in place of the draft. POST the entire object unchanged to `/api/v1/chats/{chat_id}/completions/persist`. It includes the user and assistant IDs, generation, content digest and short-lived grant. No assistant is stored until this request succeeds. A previously completed generation may instead return its stored JSON receipt immediately.

The server verifies the owner, global scope, chat, input, assistant, original history and exact content before committing. Both transports check the saved reply, parent and resulting history revision against the original operation before acknowledging success. Retrying the same request within five minutes returns the same saved assistant and parent with `Idempotency-Replayed: true`. Treat the grant as opaque and keep it out of logs. Do not send protected text through the legacy persistence path.

| Outcome | Recovery |
| --- | --- |
| 409 before generation, missing snapshot, changed settings or history | Reload the authoritative conversation and check eligibility. |
| 403, 413, 422, 429 or missing credentials | Check policy, quota, request or credentials before trying again. An unavailable stream requires base completion. |
| Dropped stream, `stream_incomplete`, or missing terminal proof | Keep any text as an unsaved draft. No protected commit is authorized. |
| 403 `invalid_persist_grant` | Expired, altered or mismatched proof. Reconcile by stable ID. |
| 409 `generation_fence_changed` with `saved: false` | Retain the draft. No reply or branch was added. Reload before another action. |
| Lost response, 503 `persistence_unknown` or degraded validation | Read by stable ID before retrying. A matching receipt confirms persistence. Never infer failure or duplicate the reply. |

## Server configuration

Set `ROLEPLAY_RESUME_SIGNING_SECRET` to a dedicated high-entropy server secret (at least 32 random bytes, encoded as hex) on every replica. During rotation set `ROLEPLAY_RESUME_SECONDARY_SIGNING_SECRET` to the previous secret for the remaining grant lifetime. The secondary key alone cannot enable streaming. Keep both separate from API keys, authentication keys and public material. Missing or unsuitable primary material disables the optional feature and leaves base completion available.

See the [accepted conversation decision](../../backlog/decisions/002-character-conversation-behavior-snapshot-and-fenced-completion.md) and [history ownership decision](../ADR/049-chat-history-selection-ownership.md). The existing contract covers this feature without a new ADR.
