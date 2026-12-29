# ADR-163 — Editable Research Studio presentations

**Status** Accepted

**Date** 2026-12-11

**Backfilled from** not backfilled

**Decision owner** Research Studio workspace owner

**Related task** TASK-12464.16.8 and Chatbook TASK-1602.16.8

**Related plan** [Studio file exchange](https://github.com/rmusser01/tldw_server/blob/dev/Docs/API/sync-v2.md#research-studio-files)

## Decision

An editable Research Studio presentation belongs to the owned workspace. The owner explicitly chose one editable project on both sides and an independent original in Slides. This extends Chatbook ADR-385 and server ADR-162. A workspace project is the saved structured JSON deck itself. A generated card starts with its pinned Slides revision. Its first workspace edit saves a self-contained revision under the same card identity and retains the source associations. It never patches the Slides project, its history, its output records or other cards.

The project title and slide contents live in the deck. The workspace card can keep a separate label and accompanying text. New projects start with a matching label. Edit ordered slides, their notes, images and narration under an optimistic version. Moving a slide moves its links. Unlinking or deleting one slide retires bytes only after their last reference disappears. The same Studio file selection covers these saved revisions, including in owned shared workspaces. Pending drafts stay local. PDF and PPTX stay file attachments.

## Contract

Use the existing authenticated workspace artifact file PUT. Version zero creates a new JSON presentation with a fresh artifact UUID, its first complete slide and all media in one owner transaction. It cannot replace an existing item. Positive versions still require the current draft and preserve existing file behavior. The ordinary file GET retrieves the current revision or its exact native source. Validate every save before exposing the revision. Keep the existing bounded transfer, atomic receipt, pinned retry, removal and whole-project conflict review. Concurrent edits require an explicit choice. No automatic merging by position, slide text or title.

## Alternatives considered

Writing to the separately owned Slides database could alter unrelated workspace cards and require coordinated commits across stores. A second project table or duplicate card would split history and require adopting existing decks. Publishing metadata and bytes in two steps could expose a broken project after interruption.

## Consequences

The same project can be opened offline in Chatbook and edited in the server workspace. Editing a large deck transfers a complete revision. Independent specialist history, generation settings, executable HTML and publication remain outside this contract.
