---
id: TASK-16152
title: Sync Reading List annotations, links, searches and kept copies
status: To Do
labels:
- sync
- reading-list
---

Companion task in tldw_chatbook is TASK-45613. The cross-product field definitions and examples are in that repository’s `Docs/Development/Reading-List-sync.md`. The current native bookmark endpoints are documented in the [Reading List API](../../Docs/API-related/Reading_List_API.md).

## Acceptance criteria

- [ ] Map highlights, saved searches, Note links and Media provenance through the authenticated personal dataset. Preserve exact anchor and annotation data, handle a missing Note without losing the link, and expose explicit conflict/adoption decisions.
- [ ] Export and restore kept copies as versioned, content-addressed bytes with size/digest verification. Keep owner paths, processing state and unrelated snapshots private. Include quota refusal, corruption and interrupted transfer tests.
- [ ] Verify both directions with the ordinary Reading List API, Chatbook Collections, two enrolled devices, conflicting edits and an offline restart. Exercise both supported native storage backends.
- [ ] Qualify any shared permanent deletion against later device reconnection and restoration of an older home backup.

