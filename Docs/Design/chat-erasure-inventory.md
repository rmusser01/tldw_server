# Where chat text is kept, and what account erasure does with it

Surveyed 2026-12-28 at `997588af845` (TASK-18530). The chat database was checked against a freshly created schema. The other stores were found by reading code, without running them.

## Chat database (ChaChaNotes)

"Linked" rows name an erased chat. Workspace erasure removes linked rows only. Chat erasure also removes the owner's rows that name no chat or one deleted earlier. In a SQLite file, rows of another owner stay when a startup receipt proves that owner. SQLite stores no owner on `generation_jobs`, `generated_documents`, `dictionary_transform_activity`, `feedback_idempotency` and `conversation_clusters`, so their rows without a living chat go whoever made them.

Two rules for owners apply in a SQLite file. A chat is erased only when it carries the account's label or a receipt names the account, so a chat with an old device label and no receipt stays (TASK-17819). A copy without a living chat goes unless a receipt proves another owner. An owner without any receipt can therefore keep a chat and lose such copies.

| Table | Chat text | Decision |
|---|---|---|
| `conversations`, `messages` and their cascading children (images, files, metadata, settings, ratings) | Everything | Erased. In a SQLite file, a chat with an old device label and no startup receipt stays (TASK-17819) |
| `sync_log` | Snapshots of chats and messages | Erased, including those of chats deleted for good earlier. Delete events stay. Workspace erasure removes only the snapshots of chats that still exist. On PostgreSQL, rows of a converted library that carry an old device label match no account and stay |
| `messages_fts`, `conversations_fts` | SQLite search index of messages and titles | Emptied and filled again from the chats that are left, because the index keeps deleted words and merging it does not always remove them. Other writers to the file wait while every remaining chat is read: 100,000 messages of 80 words took 42 seconds on a busy machine |
| Unused pages of the SQLite file and its write-ahead log | Any deleted text, until SQLite reuses the space | Kept, for every erasure category (TASK-18535) |
| `generated_documents` | Title and content | Erased, including imported documents whose chat was not imported. Watchlist briefings that name no chat stay |
| `generation_jobs` | Result | Erased |
| `chat_macro_runs`, `chat_macro_run_branches` | Arguments, context, output | Erased, also by workspace |
| `buddy_turns` | Chat title | Erased when linked, also by workspace |
| `voice_sessions` | The whole conversation. The writer never records a chat | Erased |
| `dictionary_transform_activity` | 280-character previews | Erased |
| `persona_memory_entries` | Facts extracted from a chat, and persona turns word for word | Erased. Memories typed by the user stay. Two remainders look the same as typed ones and stay too: facts whose chat was deleted before the erasure, and `legacy_semantic` rows copied from the personalization store (TASK-18532). Workspace erasure also removes the entries of session-scoped personas whose session is bound to one of its chats, which are usage events. Without chat erasure three remainders stay: turns of persistent personas, whose memories name no session; those of sessions whose workspace chat was deleted earlier; and replies in persona-backed chats with `read_write` memory, which name neither session nor chat (TASK-18532) |
| `persona_session_transcripts` | Persona turns | Text erased, header stays so an old session cannot publish it again. Workspace erasure does this for the sessions bound to its chats |
| `research_chat_chunks` | Pieces of files attached to workspace chats that a device never finished sending. They expire only when the owner sends another | Erased, also with the workspaces |
| `research_studio_chunks` | None: the same for files of workspace artifacts | Kept by chat erasure, erased with the workspaces |
| `native_chat_operations` | The new chat's title in the stored request | Text erased, key stays used so a replay cannot recreate the chat |
| `feedback_idempotency` | Rating notes, kept five minutes | Erased. On PostgreSQL an unfinished rating has no owner, so only expired ones go |
| `conversation_clusters` | Topic label as title | Erased when no other chat uses the cluster. PostgreSQL rows are shared and name no owner: a topic left behind by a renamed chat stays, and a row another owner also uses can go until their next clustering writes it again |
| `notes`, `flashcards` | Text the user chose to save | Kept: separate categories (`notes`; study data in PR 5963) |
| `study_packs`, `flashcard_citations`, `flashcard_review_sessions` and other study tables with sources | The full text of messages the user chose as study sources, and quotes from them | Kept: study data. PR 5963 erases it together with its `sync_log` snapshots |
| `writing_*`, `manuscript_*` | None copied by the server, but the user can paste some, and `writing_wordclouds` counts its words | Kept: no erasure category covers writing data yet (TASK-18572) |
| `keywords` | Single words that auto-tagging takes from messages | Kept: shared with notes and other content (TASK-18532) |
| `native_chat_asset_claims`, candidates | None, but they can keep a fork's files on disk | Kept (TASK-18532) |
| `workspace_notes`, `workspace_artifacts` | Text saved in a workspace | Kept by chat erasure, erased with the workspace |
| `study_assistant_messages` | Questions about study material | Kept: study data |
| `sync_outbox`, the other `research_chat_*` tables, `research_quick_note_links`, startup receipts, voice and persona event tables | Ids, digests and counts only | Kept |

## Other stores: not erased yet

| Store | Chat text | Task |
|---|---|---|
| Sync v2 `sync_envelopes` and chat image blobs | Titles and full messages | TASK-18571 |
| Sync H4 `sync_v2_chat_h4.db` and its blobs | Full messages | TASK-18571 |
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
