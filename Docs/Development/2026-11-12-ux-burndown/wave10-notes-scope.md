# Wave 10 scope: Notes (2026-12-10)

This re-checks Wave 10 against dev `5dc32728de` (2026-12-10). The re-triage behind it was done on 11-12. Since then the owner's ADR-142 work (#4401, `1a1d4a4408` and its follow-ups, 12-05/06) has fixed part of every item. Five open #3132 drafts (#4446, #4444, #4240, #4332 and #4202, all updated in December) edit the same Notes and side-panel Chat files.

Paths: `N/` is `apps/packages/ui/src/components/Notes/`, and `BE/` is `tldw_Server_API/app/`.

## Status on dev

| Item | Status | What is left |
|---|---|---|
| NO-03 responsive widths | Partly fixed | Sidebar search and sort: fixed by ADR-142 (search has its own row; the fixed 160px sort is gone). Open: from 768 to 1279px, Save & new and Create study pack still show inline (`N/NotesEditorHeader.tsx:583, :685`); the editor column has no max width (`N/NotesEditorPane.tsx:983`); the keyboard tips aren't hidden on touch (`NotesEditorPane.tsx:1124`, `NotesSidebar.tsx:1075`); there's no phone Details disclosure. |
| NL-06 permanent delete [17] | Mostly fixed | ADR-142 added `DELETE /notes/{id}/purge`, `POST /notes/trash/empty`, a guarded `purge_deleted_note` and the Trash UI. Open: the 30-day auto-purge; the Sync v2 id-only tombstone (a purge publishes nothing today, `notes.py:7782-7791`); MCP's permanent delete still uses the unguarded `delete_note(hard_delete=True)` (`notes_module.py:2038`); no Vitest covers the Trash purge UI. ADR-142 §5 and the confirm copy say cloud backup history is kept, which doesn't match decision 17. |
| NL-10 pins [13, 18] | Pins open; the rest mostly fixed | No pin column on notes or conversations (`chacha/schema_sql.py:493-502, :252-266`). Pins are a local setting sorted per page (`N/NotesManagerPage.tsx:511-517`). Collections are a single column with "Auto-matched", but they don't say which rule matched. The saved-filter suffix is still the tag count with no noun (`N/NotesSidebar.tsx:867`). Folders go to E7 (#3131) [18]. |
| XP-03 slice 1 | Partly fixed | The toast with "Open note" is done (`saved-answer-note-toast.tsx`). Open: no `from-chat` tag on the save (`Message.tsx:1462-1474`; the server already accepts `tags`); the transcript-selection save (`Playground.tsx:4076-4111`) has neither; the editor header's backlink can't be clicked (`N/NotesEditorHeader.tsx:505-516`, and the `openingLinkedChat` prop isn't used). |
| XP-14 Notes lines and the backlink resolving state | Partly fixed | Raw ids are gone. Open: `useNotesConversationLabels` reports labels only, so the header can't tell resolving, missing and untitled apart. A chat with no title resolves to `null` and is never marked missing (`notes-manager-utils.ts:250-265`). |
| XS-13 slice 1 | Partly fixed | The toast's "Open note" link is done. Open: the quick-save modal has no tags field; the save always sends `keywords:[captured]` (`sidepanel-chat.tsx:1000`); the toast borrows a Notes string, uses antd's deprecated `btn` and navigates the web-hosted side panel away; a captured note's origin reads "Editing: Manual" (`useNotesEditorState.tsx:3331-3338`). |
| XP-04 note side | Broken | ADR-142 added "Chat about this note" (`N/NotesEditorHeader.tsx:284-292`). It goes to `/chat?noteId=<id>&prompt=<up to 1,500 characters of the note>` (`NotesManagerPage.tsx:2685-2691`), but nothing reads either parameter. The user lands on an empty chat, and the note's text ends up in the address bar and the browser history. Fix: reuse decision 4's note attachment (`noteToPinnedResult`, `AttachedNoteChips`, `appendPinnedContext`), and keep note text out of the URL. |

## Plan

Lanes, each test-first:
- **10A, backend NL-06:** add the retention job (`NOTES_TRASH_RETENTION_DAYS=30`, registered as a cleanup `WorkerSpec`, off in test mode). Publish an id-only tombstone on purge under the #3198 rule (D7 §5.4 and Q8; skip the note if Sync already tombstoned it; never block). Route MCP's permanent delete through `purge_deleted_note`. Add SQLite and Postgres tests and refresh the OpenAPI fingerprint. Keep the shipped 409 for "not in Trash".
- **10B, backend NL-10 pins:** one migration, SQLite 91→92 and Postgres 97→98, adding a nullable `pinned_at` to `notes` and `conversations`. Add `PUT`/`DELETE /notes/{id}/pin`, `POST /notes/pins/import` and a `pinned_first` option on the list and search endpoints. A pin changes neither `version` nor `last_modified`. Relevance sort ignores pins.
- **10C, frontend NL-10:** server pins with an optimistic toggle and rollback, a one-time import of local pins, and the local setting kept as a fallback for older servers. Saved filters read "(2 tags)". Collections say "Auto (tag: x)" or "Auto (text match)".
- **10D, frontend G08:** XP-03 tags and the header button; the XP-14 resolving states; XS-13 slice 1; the XP-04 fix.
- **10E, frontend NO-03:** steps 2 to 5 (the step-1 icon dropdown is dropped: it would break NL-07's tests and the tutorial contract). Compact list rows move to the NL-04 density work.

## Owner decisions (2026-12-10)

The owner answered decisions 28 to 31 as recommended; the plan's decisions section has the full text. Their effect on this plan:
- **28:** 10A publishes the tombstone and adds the 30-day auto-purge. ADR-142 §5 is amended to match.
- **29:** 10B is REST only. The Sync v2 pin domain lands with #3182.
- **30:** 10A and 10B go first. 10C to 10E wait for the #3132 drafts and build on them.
- **31:** XP-04 starts a new chat with the note attached as a chip.
- **32** (12-10, after the backend review): the first auto-purge gives existing Trash 30 days from that run, instead of deleting it at once.

Defaults taken without asking, since each follows an existing rule or the shipped behaviour:
- A purge on a blocked dataset deletes locally and publishes nothing (Q8: never block).
- "Not in Trash" keeps the shipped 409.
- Best-match sort ignores pins.
- The "captured" tag stays locked in the quick-save modal, so the Inbox view keeps working.
- XP-03 also tags the transcript-selection save.
- A linked chat that can't be found shows "Chat unavailable" and can't be clicked.
