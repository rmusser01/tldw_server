# Where chat text is kept, and what account erasure does with it

Surveyed 2026-12-28 at `997588af845` (TASK-18530). The chat database was checked against a freshly created schema. The other stores were found by reading code, without running them.

## Chat database (ChaChaNotes)

"Linked" rows name an erased chat. Workspace erasure removes linked rows only. Chat erasure also removes the owner's rows that name no chat or one deleted earlier.

| Table | Chat text | Decision |
|---|---|---|
| `conversations`, `messages` and their cascading children (images, files, metadata, settings, ratings) | Everything | Erased |
| `sync_log` | Snapshots of chats and messages | Erased, delete events stay |
| `generated_documents` | Title and content | Erased when linked. Rows without a chat are watchlist briefings and stay |
| `generation_jobs` | Result | Erased |
| `chat_macro_runs`, `chat_macro_run_branches` | Arguments, context, output | Erased, also by workspace |
| `buddy_turns` | Chat title | Erased when linked, also by workspace |
| `voice_sessions` | The whole conversation. The writer never records a chat | Erased |
| `dictionary_transform_activity` | 280-character previews | Erased |
| `persona_memory_entries` | Facts extracted from a chat, and persona turns word for word | Erased. Memories typed by the user stay |
| `persona_session_transcripts` | Persona turns | Text erased, header stays so an old session cannot publish it again |
| `native_chat_operations` | The new chat's title in the stored request | Text erased, key stays used so a replay cannot recreate the chat |
| `feedback_idempotency` | Rating notes, kept five minutes | Erased. On PostgreSQL an unfinished rating has no owner, so only expired ones go |
| `conversation_clusters` | Topic label as title | Erased when no other chat uses the cluster |
| `notes`, `flashcards` | Text the user chose to save | Kept: separate categories (`notes`; study data in PR 5963) |
| `study_assistant_messages` | Questions about study material | Kept: study data |
| `sync_outbox`, `research_chat_*`, startup receipts, voice and persona event tables | Ids, digests and counts only | Kept |

## Other stores: not erased yet

| Store | Chat text | Task |
|---|---|---|
| Sync v2 `sync_envelopes` and chat image blobs | Titles and full messages | TASK-18531 |
| Sync H4 `sync_v2_chat_h4.db` and its blobs | Full messages | TASK-18531 |
| Chat workflows | Questions, answers, debate rounds | TASK-18532 |
| Slides made from a chat | Slides and source text | TASK-18532 |
| Saved chat videos | Prompt, title, video | TASK-18532 |
| Data tables made from a chat | Extracted rows, snapshots | TASK-18532 |
| Research sessions, scheduled questions | Question, answer, excerpts | TASK-18532 |
| Personalization `semantic_memories`, `companion_activity_events` | Persona replies, previews | TASK-18532 |
| `tts_history` | Text read aloud, on by default, kept 90 days, not marked as chat | TASK-18532 |
| Chatbook exports | Whole chats, 24-hour expiry | TASK-18532 |
| RAG example and rewrite files | Short excerpts | TASK-18532 |
| Guardian `self_monitoring_alerts` | 200 characters | TASK-18533 |
| Shared topic alerts, moderation review, notification log and digests | Short excerpts | TASK-18533 |
| Jobs payloads and archive | Prompts, macro arguments | TASK-18533 |
| Audit fallback queue files | Slash-command arguments | TASK-18533 |
| Shared agent sessions (ACP) | Agent prompts and replies; whether these count as chats is undecided | TASK-18533 |
| Backups and admin bundles | The whole database | TASK-18533 (needs a retention policy) |

Unconfirmed: whether workflow step outputs keep a chat reply, and whether sync payloads are encrypted at rest.
